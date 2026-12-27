"""1.9: save episodes as a LeRobot-style dataset (v2.1 layout: parquet per episode + mp4 per camera + meta/*.json[l]).

    rec = DemoRecorder("datasets/hero_gt", arm, fps=10, cameras=("overhead", "wrist"))
    skills = rec.wrap_skills(ClassicalSkills(arm).as_dict())      # marks where each skill starts and ends
    rec.start_episode("tidy the table: fruit in the bowl, blocks in the bin", seed=404)
    ... run the Executive ...
    rec.end_episode(success=True)

While an episode is open the arm's `wait` is replaced by one that takes a sample every 1/fps seconds of simulated time:
observation.state = the six joint positions, action = the six joint position targets in force at that moment (what the
controller was told to do next), plus one frame per camera. The skill segments (name, arguments, first/last frame, result)
go into meta/episodes.jsonl, which the LeRobot loader ignores and Phase 3 training can use to cut the data per skill.
The LeRobot package itself is not needed to write the dataset (pyarrow, imageio-ffmpeg are), nor to read it back with `load_episode`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

CODEBASE_VERSION = "v2.1"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def step_text(skill: str, args: dict) -> str:
    """The Executive's step wording for one skill call; this is the task string a VLA is trained on (row 3.3)."""
    name = lambda k: str(args.get(k, "")).replace("_", " ")
    if skill == "pick":
        return f"pick up the {name('object')}"
    if skill == "place":
        return f"put it in the {name('container')}"
    return skill if not args else f"{skill} " + " ".join(name(k) for k in args)


class DemoRecorder:
    def __init__(self, root, arm, fps: int = 10, cameras=("overhead",), robot_type: str = "so101_sim", image_scale: float = 1.0,
                 use_crop: bool = False):
        """use_crop: cameras with `crop`/`crop_size` in their config are cropped to the work area and resized (smartarm.camera_crop.view)
        instead of scaled by image_scale."""
        self.root, self.arm, self.fps, self.cameras = Path(root), arm, int(fps), tuple(cameras)
        self.robot_type, self.scale, self.use_crop = robot_type, image_scale, use_crop
        self.joints = list(getattr(arm, "joint_names", JOINTS))
        (self.root / "meta").mkdir(parents=True, exist_ok=True)
        self.episodes: list[dict] = []
        self.tasks: dict[str, int] = {}
        self.total_frames = 0
        self._ep = None
        self._orig_wait = None
        self.stills: dict[str, np.ndarray] = {}      # cameras that repeat one picture for the whole episode (the marked target snapshot)
        self.tier = "scripted"          # who produced the actions: scripted | classical | vla | human
        self.takeover = False           # set True when a human or the classical tier took over from a VLA
        self._load_existing()

    # ---- existing dataset (append across runs) -------------------------------------------------
    def _load_existing(self) -> None:
        ep, tk = self.root / "meta" / "episodes.jsonl", self.root / "meta" / "tasks.jsonl"
        if ep.exists():
            self.episodes = [json.loads(line) for line in ep.read_text().splitlines() if line.strip()]
            self.total_frames = sum(e["length"] for e in self.episodes)
        if tk.exists():
            for line in tk.read_text().splitlines():
                if line.strip():
                    d = json.loads(line)
                    self.tasks[d["task"]] = d["task_index"]

    # ---- episode control -----------------------------------------------------------------------
    def start_episode(self, task: str, **meta) -> None:
        if self._ep is not None:
            raise RuntimeError("an episode is already open")
        self.tasks.setdefault(task, len(self.tasks))
        self._ep = dict(task=task, meta=meta, state=[], action=[], t=[], frames={c: [] for c in self.cameras}, segments=[], open=None)
        self._clock = float(self.arm.world.data.time)
        self._next = self._clock
        self._orig_wait = self.arm.wait
        self.arm.wait = self._wait                         # instance attribute shadows the method
        self._sample()

    def end_episode(self, success: bool, discard: bool = False, **meta) -> dict | None:
        ep = self._ep
        if ep is None:
            raise RuntimeError("no episode is open")
        self.arm.wait = self._orig_wait
        del self.arm.wait                                  # back to the class method
        self._ep = None
        if discard or len(ep["state"]) < 2:
            return None
        idx = len(self.episodes)
        n = len(ep["state"])
        self._write_parquet(idx, ep, n)
        self._write_videos(idx, ep)
        failures = [g["failure"] for g in ep["segments"] if g.get("failure")]
        rec = dict(episode_index=idx, tasks=[ep["task"]], length=n, success=bool(success), skills=ep["segments"],
                   outcome="success" if success else "failure",
                   failure_code=failures[-1] if (failures and not success) else None,
                   duration_s=round(n / self.fps, 3),
                   takeover=any(g.get("takeover") for g in ep["segments"]) or bool(self.takeover),
                   tier=self.tier, **ep["meta"], **meta)
        self.episodes.append(rec)
        self.total_frames += n
        self._write_meta()
        return rec

    # ---- sampling -----------------------------------------------------------------------------
    def _wait(self, seconds: float) -> None:
        w = self.arm.world
        end = float(w.data.time) + seconds
        while self._next <= end - 1e-9:
            gap = self._next - float(w.data.time)
            if gap > 1e-9:
                self._orig_wait(gap)
            self._sample()
            self._next += 1.0 / self.fps
        rest = end - float(w.data.time)
        if rest > 1e-9:
            self._orig_wait(rest)

    def _sample(self) -> None:
        ep, arm = self._ep, self.arm
        ep["state"].append(arm.get_joint_state().position.astype(np.float32))
        ep["action"].append(arm.get_joint_targets().astype(np.float32))
        ep["t"].append(float(arm.world.data.time) - self._clock)
        for c in self.cameras:
            ep["frames"][c].append(self._image(c))

    def _image(self, camera: str) -> np.ndarray:
        if camera in self.stills:
            return self.stills[camera]
        from .camera_crop import view
        img = self.arm.world.render(camera, False).rgb
        return view(img, self.arm.world.cfg["sim"]["cameras"][camera], self.scale, use_crop=self.use_crop)

    # ---- skill segments -----------------------------------------------------------------------
    def wrap_skills(self, skills: dict) -> dict:
        def make(name, fn):
            def run(args):
                ep = self._ep
                start = len(ep["state"]) - 1 if ep else 0     # the frame showing the scene as the skill begins
                r = fn(args)
                if self._ep is not None:
                    n_end = len(self._ep["state"]) - 1
                    self._ep["segments"].append(dict(
                        skill=name, args=dict(args), start=start, end=n_end,
                        success=bool(r.succeeded),
                        failure=r.failure_code.value if getattr(r, "failure_code", None) else None,
                        # outcome fields for tagged training (row 3.9) and the evaluation (row 4.12)
                        step=step_text(name, args),
                        duration_s=round((n_end - start) / self.fps, 3),
                        status=r.status.value if getattr(r, "status", None) else None,
                        verdict={k: [bool(v[0]), round(float(v[1]), 3)] for k, v in (getattr(r, "post", None) or {}).items()},
                        takeover=bool(self.takeover),
                        tier=self.tier))
                return r
            return run
        return {k: make(k, f) for k, f in skills.items()}

    # ---- writing ------------------------------------------------------------------------------
    def _chunk(self, idx: int) -> str:
        return f"chunk-{idx // 1000:03d}"

    def _write_parquet(self, idx: int, ep: dict, n: int) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq
        offset = self.total_frames
        table = pa.table({
            "observation.state": pa.array([s.tolist() for s in ep["state"]], pa.list_(pa.float32())),
            "action": pa.array([a.tolist() for a in ep["action"]], pa.list_(pa.float32())),
            "timestamp": pa.array([i / self.fps for i in range(n)], pa.float32()),
            "frame_index": pa.array(range(n), pa.int64()),
            "episode_index": pa.array([idx] * n, pa.int64()),
            "index": pa.array(range(offset, offset + n), pa.int64()),
            "task_index": pa.array([self.tasks[ep["task"]]] * n, pa.int64()),
        })
        path = self.root / "data" / self._chunk(idx) / f"episode_{idx:06d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)

    def _write_videos(self, idx: int, ep: dict) -> None:
        import imageio
        for c in self.cameras:
            path = self.root / "videos" / self._chunk(idx) / f"observation.images.{c}" / f"episode_{idx:06d}.mp4"
            path.parent.mkdir(parents=True, exist_ok=True)
            with imageio.get_writer(path, fps=self.fps, codec="libx264", pixelformat="yuv420p", macro_block_size=2,
                                    ffmpeg_params=["-crf", "18"]) as wr:
                for f in ep["frames"][c]:
                    wr.append_data(f)

    def _write_meta(self) -> None:
        meta = self.root / "meta"
        (meta / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in self.episodes))
        (meta / "tasks.jsonl").write_text("".join(json.dumps({"task_index": i, "task": t}) + "\n" for t, i in self.tasks.items()))
        feats = {
            "observation.state": {"dtype": "float32", "shape": [len(self.joints)], "names": self.joints},
            "action": {"dtype": "float32", "shape": [len(self.joints)], "names": self.joints},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        }
        for c in self.cameras:
            h, w = self._image(c).shape[:2]
            feats[f"observation.images.{c}"] = {"dtype": "video", "shape": [h, w, 3], "names": ["height", "width", "channels"],
                                                "info": {"video.fps": float(self.fps), "video.codec": "h264", "video.pix_fmt": "yuv420p",
                                                         "video.is_depth_map": False, "has_audio": False}}
        info = dict(codebase_version=CODEBASE_VERSION, robot_type=self.robot_type, total_episodes=len(self.episodes),
                    total_frames=self.total_frames, total_tasks=len(self.tasks), total_videos=len(self.episodes) * len(self.cameras),
                    total_chunks=math.ceil(len(self.episodes) / 1000), chunks_size=1000, fps=self.fps,
                    splits={"train": f"0:{len(self.episodes)}"},
                    data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                    video_path="videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4", features=feats)
        (meta / "info.json").write_text(json.dumps(info, indent=2))


def load_episode(root, idx: int) -> dict:
    """Read one episode back: {'state', 'action', 'timestamp', 'task_index', 'info', 'episode'} as numpy arrays / dicts."""
    import pyarrow.parquet as pq
    root = Path(root)
    info = json.loads((root / "meta" / "info.json").read_text())
    t = pq.read_table(root / "data" / f"chunk-{idx // 1000:03d}" / f"episode_{idx:06d}.parquet").to_pydict()
    eps = [json.loads(line) for line in (root / "meta" / "episodes.jsonl").read_text().splitlines() if line.strip()]
    return dict(state=np.array(t["observation.state"], np.float32), action=np.array(t["action"], np.float32),
                timestamp=np.array(t["timestamp"]), task_index=np.array(t["task_index"]), index=np.array(t["index"]),
                info=info, episode=eps[idx])
