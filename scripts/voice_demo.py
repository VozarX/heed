"""Row 2.7: talk to the simulated arm. Hold F9 on Windows (tools/hold_to_talk.py), speak, and watch the terminal.

    python3 -m scripts.voice_demo                       # voice: clips from audio_in/ (Windows recorder), all six objects on the table
    python3 -m scripts.voice_demo --type                # no microphone: type the sentences
    python3 -m scripts.voice_demo --perception          # the arm sees only through the camera (oracle names; --namer siglip for the real namer)
    python3 -m scripts.voice_demo --seed 9600 --objects apple,banana,blue_block,green_block
    python3 -m scripts.voice_demo --reset-after 1       # type "reset" or say "reset the table" to scatter the objects again (always works)

Say or type: "tidy the table", "put the banana in the bowl", "now stack the blocks, blue at the bottom", "yes" (after a question). The table keeps its
state between commands. Every command is logged to results/voice_demo.jsonl (heard sentence, goal, replies, failures, simulator verdict, cost).
Run headless like the other scripts: xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python3 -m scripts.voice_demo
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from smartarm.config import REPO_ROOT, load_config
from smartarm.core import Executive, check_truth
from smartarm.llm import LLMClient
from smartarm.llm.scene import SceneDescription
from smartarm.session import Session

RESET_WORDS = {"reset", "reset the table", "start over", "scatter the objects"}


def build(args):
    from smartarm.hardware.sim_arm import SimArm
    from smartarm.skills import ClassicalSkills, GroundTruthState

    arm = SimArm()
    world = arm.world
    names = args.objects.split(",") if args.objects else None

    def layout(seed):
        world.reset(seed, names)
        world.step(0.5)
        sk.recover({})

    if args.perception:
        from smartarm.evaluation import _camera_stack
        sk, model, ex = _camera_stack(arm, world, {"namer": args.namer})
        scene_fn = lambda: SceneDescription.from_perception(model)
    else:
        sk = ClassicalSkills(arm)
        ex = Executive(sk.as_dict(), GroundTruthState(world))
        scene_fn = lambda: SceneDescription.from_truth(world, names=names)
    ex.max_replans = args.replans
    layout(args.seed)
    truth_fn = lambda goal: {r.key(): bool(check_truth(r, world)[0]) for r in goal.relations}
    if args.perception:
        positions = lambda: {k: tuple(v) for k, v in model.xy.items()}
    else:
        positions = lambda: {n: tuple(p.position[:2]) for n, p in world.object_poses().items()}
    return world, layout, Session(LLMClient.from_config(name=args.provider), ex, scene_fn, truth_fn, now=lambda: world.data.time,
                                  positions_fn=positions, order=args.order)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", action="store_true", help="type sentences instead of listening")
    ap.add_argument("--perception", action="store_true")
    ap.add_argument("--namer", default="oracle")
    ap.add_argument("--seed", type=int, default=9600)
    ap.add_argument("--objects")
    ap.add_argument("--provider")
    ap.add_argument("--order", default="strategy", choices=["naive", "strategy"], help="2.8: pick order (default: rollers and far objects first, hard ones last)")
    ap.add_argument("--replans", type=int, default=2)
    ap.add_argument("--dir", default=str(REPO_ROOT / "audio_in"))
    ap.add_argument("--log", default=str(REPO_ROOT / "results" / "voice_demo.jsonl"))
    ap.add_argument("--model", help="speech model size, e.g. base.en")
    a = ap.parse_args(argv)

    world, layout, session = build(a)
    session.on_say = lambda s: print(f"\nRobot: {s}", flush=True)
    Path(a.log).parent.mkdir(parents=True, exist_ok=True)
    seed = [a.seed]
    total = [0.0]

    def handle_sentence(text: str, extra: dict | None = None):
        if text.strip(" .!").lower() in RESET_WORDS:
            seed[0] += 1
            layout(seed[0])
            session.history.clear()
            print(f"  (table reset, layout {seed[0]})\n")
            return
        t0 = time.time()
        out = session.say(text)
        total[0] += out.cost_usd
        print(f"Robot: {out.reply}" if out.goal is not None else f"\nRobot: {out.reply}")
        if out.goal is not None:
            ok = "" if out.truth is None else "  simulator: " + ", ".join(f"{k}={'yes' if v else 'NO'}" for k, v in out.truth.items())
            print(f"  [{'done' if out.done else 'not done'}; {out.steps} steps, {out.replans} replans, {out.seconds:.0f} s, ${out.cost_usd:.4f}]{ok}")
        print()
        with open(a.log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "heard": text, "plan_say": out.plan_say, "reply": out.reply, "goal": out.goal, "done": out.done,
                                "unmet": out.unmet, "failures": out.failures, "replans": out.replans, "steps": out.steps, "truth": out.truth,
                                "cost_usd": round(out.cost_usd, 5), "tokens": out.tokens, "wall_seconds": round(time.time() - t0, 1), **(extra or {})}) + "\n")

    print("Scene:\n" + session.scene_fn().text() + "\n")
    if a.type:
        print("Type a command (empty line or Ctrl+C to quit).")
        while True:
            try:
                text = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not text:
                break
            handle_sentence(text)
        print(f"Session cost about ${total[0]:.4f}")
        return 0

    from smartarm.speech.stt import Transcriber
    from smartarm.speech.watch import ClipWatcher
    from scripts.listen import vocabulary

    cfg = load_config()
    tr = Transcriber.from_config(cfg, **({"model_size": a.model} if a.model else {}))
    vocab = vocabulary(cfg)

    def on_clip(clip: Path):
        t = tr.transcribe(clip, vocab)
        if not t.ok:
            print(f"(heard nothing usable: {t.reason})")
            return
        print(f'You: "{t.text}"   [{t.seconds:.1f} s to transcribe]')
        handle_sentence(t.text, {"clip": clip.name, "stt_seconds": round(t.seconds, 2)})

    def safe(clip):
        try:
            on_clip(clip)
        except Exception as e:     # one bad command must not end the session
            print(f"{clip.name}: {type(e).__name__}: {e}")

    print(f"Listening for clips in {a.dir}. Hold F9 in tools\\hold_to_talk.py (Windows) to talk. Ctrl+C to stop.")
    try:
        ClipWatcher(a.dir).loop(safe)
    except KeyboardInterrupt:
        pass
    print(f"Session cost about ${total[0]:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
