"""MuJoCo tidy-table world: an arm (SO-101 by default, or a profile from configs/arms/) on a table with a bowl, a bin, fruits and blocks.

The scene is assembled in code (MjSpec) around the unmodified SO-101 model, so the
official arm file stays untouched and the layout is driven by configs/default.yaml.
"""
from __future__ import annotations

import json
import math

import mujoco
import numpy as np

from smartarm.config import REPO_ROOT, load_config
from smartarm.hardware.base import JOINT_NAMES, CameraFrame, Pose


# ---- small quaternion helpers (w, x, y, z) -----------------------------------
def _qmul(a, b):
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
    return out


def _qaxis(axis, angle):
    out = np.zeros(4)
    mujoco.mju_axisAngle2Quat(out, np.asarray(axis, float), float(angle))
    return out


def _mat_to_quat(mat3):
    out = np.zeros(4)
    mujoco.mju_mat2Quat(out, np.asarray(mat3, float).reshape(9))
    return out


def _euler_deg_to_quat(euler_deg):
    q = np.array([1.0, 0, 0, 0])
    for axis, deg in zip(([1, 0, 0], [0, 1, 0], [0, 0, 1]), euler_deg):
        q = _qmul(q, _qaxis(axis, math.radians(deg)))
    return q


# The container floors are 4 mm thick on top of the table; thin objects (a pencil, a coin) dropped on a 4 mm slab sank through it. The slab now reaches 2 cm below the
# table surface (hidden by the table; the top, and so every height the skills use, is unchanged).
FLOOR_DEPTH = 0.02


class SimWorld:
    def __init__(self, cfg: dict | None = None, seed: int | None = None):
        self.cfg = cfg or load_config()
        sim = self.cfg["sim"]
        self._seed = sim["seed"] if seed is None else seed
        self.object_cfg = {o["name"]: o for o in sim["objects"]}
        self.containers: dict[str, dict] = {}
        self.regions: dict[str, tuple] = {k: tuple(v) for k, v in sim.get("regions", {}).items()}   # name -> (x0, x1, y0, y1), table coordinates
        self.model = self._build()
        gains = self.cfg["sim"].get("arm_gain_scale")
        if gains:
            # the real UR5e is stiff and holds its own weight; the Menagerie servos (kp 500-2000) sag 5-10 mm under it. Scale stiffness and damping of the arm joints
            m = self.model
            for a in self.cfg["arm"]["actuators"][:-1]:
                i = m.actuator(a).id
                m.actuator_gainprm[i, 0] *= gains["kp"]
                m.actuator_biasprm[i, 1] *= gains["kp"]
                m.actuator_biasprm[i, 2] *= gains["kv"]
        self.data = mujoco.MjData(self.model)
        self.resets = 0               # how often the scene was laid out anew: a half-finished arm move from before it is dropped (SimArm.wait)
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        arm = self.cfg["arm"]
        self.joint_names = tuple(arm.get("joints", JOINT_NAMES))
        self.arm_qpos = [self.model.joint(n).qposadr[0] for n in self.joint_names]
        self.arm_dof = [self.model.joint(n).dofadr[0] for n in self.joint_names]
        self.arm_act = [self.model.actuator(n).id for n in arm.get("actuators", self.joint_names)]
        # actuator control = joint value x scale (1 everywhere but the gripper of some models: the Robotiq takes 0-255)
        self.ctrl_scale = np.ones(len(self.joint_names))
        self.ctrl_scale[-1] = float(arm.get("gripper_ctrl_scale", 1.0))
        # the first layout holds the seen objects only (a config with many novel objects cannot fit them all on the table at once)
        self.reset(self._seed, [n for n, o in self.object_cfg.items() if o.get("tier", "A") == "A"])

    # ---- scene construction --------------------------------------------------
    def _build(self) -> mujoco.MjModel:
        sim = self.cfg["sim"]
        spec = self._spec = mujoco.MjSpec.from_file(str(REPO_ROOT / sim["arm_model"]))
        if sim.get("base_quat"):
            spec.body(sim.get("base_body", "base")).quat = sim["base_quat"]
        if sim.get("gripper_model"):          # e.g. a Robotiq 2F-85 on the UR5e's flange
            g = sim["gripper_attach"]
            grip = mujoco.MjSpec.from_file(str(REPO_ROOT / sim["gripper_model"]))
            spec.site(g["site"]).attach_body(grip.body(g["body"]), g.get("prefix", ""), "")
        spec.option.timestep = sim["timestep"]
        # grasp-stable friction: the default soft pyramidal cone lets held objects creep under load
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.impratio = 10
        spec.option.noslip_iterations = 3
        spec.visual.global_.offwidth = 1280  # largest image we may render
        spec.visual.global_.offheight = 960
        wb = spec.worldbody

        # Lighting sets the rendered colours. The old 0.8 directional light plus MuJoCo's default headlight (diffuse 0.4,
        # specular 0.5) overexposed the scene: the green block rendered mint and the purple block pink, and OWLv2 missed
        # "a green block". These values keep rendered colours close to each object's rgba (tests/test_perception.py).
        spec.visual.headlight.ambient = [0.25, 0.25, 0.25]
        spec.visual.headlight.diffuse = [0.25, 0.25, 0.25]
        spec.visual.headlight.specular = [0.05, 0.05, 0.05]
        wb.add_light(
            pos=[0.2, 0, 1.5], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            diffuse=[0.55, 0.55, 0.55], specular=[0.05, 0.05, 0.05],
        )
        wb.add_geom(
            name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.05],
            pos=[0, 0, -0.75], rgba=[0.35, 0.37, 0.40, 1],
        )
        t = sim["table"]
        wb.add_geom(
            name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=t["half_size"],
            pos=t["center"], rgba=t["rgba"],
        )
        self._add_bowl(wb, sim["containers"]["bowl"])
        self._add_bin(wb, sim["containers"]["bin"])
        for o in sim["objects"]:
            self._add_object(wb, o)
        if any(o["kind"] == "mesh" for o in sim["objects"]):
            spec.memory = 256 * 2**20          # scans touch with many convex pieces at once; with the default MuJoCo silently drops contacts

        # cameras
        c = sim["cameras"]["overhead"]
        # image-up = world +x, image-right = world -y, looks along -z
        R = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)  # columns: camera x, y, z in world
        wb.add_camera(name="overhead", pos=c["pos"], quat=_mat_to_quat(R), fovy=c["fovy"])
        w = sim["cameras"]["wrist"]
        spec.body(w["parent"]).add_camera(
            name="wrist", pos=w["pos"], quat=_euler_deg_to_quat(w["euler_deg"]), fovy=w["fovy"]
        )
        if sim.get("jaw_pads", True):
            self._add_jaw_pads(spec)
        # a real gripper servo is current-limited; at its stall torque the sim crushes light objects
        if sim.get("gripper_force") is not None:
            force = float(sim["gripper_force"])
            spec.actuator(self.cfg["arm"].get("actuators", JOINT_NAMES)[-1]).forcerange = [-force, force]
        return spec.compile()

    # Box pads on the two jaw fingers. The meshes' convex hulls fill in the gap between the fingers, so the
    # swinging moving jaw squeezed objects out past the fingertips instead of clamping them; pads give a flat
    # pinch surface like the real rubber-padded fingers. Poses are in each body's frame, measured with the
    # gripper closed (site-frame pad boxes, inner faces at z=0 and z=2.5 when closed: fixed x[-40,8] z[-25,0], moving x[-12,10] z[2.5,26.5], y +-7 mm; thick so a squeezed ball can't tunnel through).
    # The moving pad is tilted so its face is parallel to the fixed pad at gripper = 0.45 (about a 50 mm gap). The jaw
    # hinges at the back, so at smaller openings the faces converge toward the tips (squeezing objects back into the
    # jaws, which is stable). If they diverged toward the tips, balls rolled out of the grip: tested, do not reduce this.
    _JAW_PADS = {
        "gripper": ([-0.0204, -0.00022, -0.08213], [0.70711, 0.0, 0.70711, 0.0], [0.024, 0.007, 0.0125]),
        "moving_jaw_so101_v1": ([-0.00059, -0.07497, 0.01902], [0.37584, -0.37584, 0.59895, -0.59895], [0.011, 0.007, 0.012]),
    }

    def _add_jaw_pads(self, spec) -> None:
        # the mesh hulls keep colliding with the arm but no longer with objects or the table (pads do that)
        for g in spec.geoms:
            if g.parent.name in self._JAW_PADS and g.type == mujoco.mjtGeom.mjGEOM_MESH and g.contype == 1:
                g.contype, g.conaffinity = 2, 2
        for body, (pos, quat, half) in self._JAW_PADS.items():
            spec.body(body).add_geom(
                name=f"{body}_pad", type=mujoco.mjtGeom.mjGEOM_BOX, size=half, pos=pos, quat=quat,
                contype=1, conaffinity=1, friction=[1.5, 0.02, 0.1], condim=6, rgba=[0.1, 0.1, 0.1, 0.0], group=3,
                solref=[0.004, 1.0], solimp=[0.95, 0.99, 0.001, 0.5, 2],
            )

    def _add_bowl(self, wb, c):
        cx, cy = c["center"]
        r0, h, th = c["floor_radius"], c["height"], c["wall"]
        a = math.radians(c["tilt_deg"])
        floor_top = 0.004
        r_rim = r0 + h * math.tan(a)
        r_mid = 0.5 * (r0 + r_rim)
        n = 14
        wb.add_geom(
            name="bowl_floor", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[r0 + th, (floor_top + FLOOR_DEPTH) / 2, 0], pos=[cx, cy, (floor_top - FLOOR_DEPTH) / 2], rgba=c["rgba"],
        )
        half_w = math.pi * r_rim / n * 1.15
        for k in range(n):
            th_k = 2 * math.pi * k / n
            quat = _qmul(_qaxis([0, 0, 1], th_k), _qaxis([0, 1, 0], a))
            wb.add_geom(
                name=f"bowl_wall_{k}", type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[th / 2, half_w, h / math.cos(a) / 2],
                pos=[cx + r_mid * math.cos(th_k), cy + r_mid * math.sin(th_k), floor_top + h / 2],
                quat=quat, rgba=c["rgba"],
            )
        self.containers["bowl"] = dict(
            shape="circle", center=np.array([cx, cy]), inner_radius=r_rim, floor_radius=r0,
            floor_z=floor_top, rim_z=floor_top + h,
        )

    def _add_bin(self, wb, c):
        cx, cy = c["center"]
        hx, hy = c["inner_half"]
        h, th = c["height"], c["wall"]
        floor_top = 0.004
        wb.add_geom(
            name="bin_floor", type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[hx + th, hy + th, (floor_top + FLOOR_DEPTH) / 2], pos=[cx, cy, (floor_top - FLOOR_DEPTH) / 2], rgba=c["rgba"],
        )
        z = floor_top + h / 2
        for name, size, off in (
            ("bin_wall_px", [th / 2, hy + th, h / 2], [hx + th / 2, 0]),
            ("bin_wall_nx", [th / 2, hy + th, h / 2], [-hx - th / 2, 0]),
            ("bin_wall_py", [hx + th, th / 2, h / 2], [0, hy + th / 2]),
            ("bin_wall_ny", [hx + th, th / 2, h / 2], [0, -hy - th / 2]),
        ):
            wb.add_geom(
                name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=size,
                pos=[cx + off[0], cy + off[1], z], rgba=c["rgba"],
            )
        self.containers["bin"] = dict(
            shape="box", center=np.array([cx, cy]), inner_half=np.array([hx, hy]),
            floor_z=floor_top, rim_z=floor_top + h,
        )

    def _add_object(self, wb, o):
        body = wb.add_body(name=f"obj_{o['name']}", pos=[0.2, 0, 0.5])
        body.add_freejoint(name=f"{o['name']}_free")
        kind, size = o["kind"], list(o["size"])
        common = dict(rgba=o["rgba"], mass=o["mass"], friction=[1.2, 0.01, 0.001])
        if kind == "sphere":
            body.add_geom(name=f"{o['name']}_geom", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[size[0], 0, 0], **common)
            o["_rest_z"], o["_extent"] = size[0], size[0]
        elif kind == "box":
            body.add_geom(name=f"{o['name']}_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=size, **common)
            o["_rest_z"], o["_extent"] = size[2], math.hypot(size[0], size[1])
        elif kind == "capsule" and o.get("chain"):
            # a bent object (banana): a short chain of capsules along its centreline instead of one straight capsule.
            # The chain file is in the body frame for radius c["radius"]; size[0] scales it (S2 changes sizes).
            c = json.load(open(REPO_ROOT / o["chain"]))
            k = size[0] / c["radius"]
            pts = np.array(c["points"], float) * k
            n = len(pts) - 1
            geom_common = {**common, "mass": o["mass"] / n}
            for i in range(n):
                body.add_geom(
                    name=f"{o['name']}_geom" + (str(i) if i else ""), type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                    fromto=[*pts[i], *pts[i + 1]], size=[size[0], 0, 0], **geom_common,
                )
            o["_rest_z"], o["_extent"] = size[0], 0.8 * (size[0] + float(np.abs(pts[:, 0]).max()))
        elif kind == "capsule":
            # capsule axis is local z; lay it along the body's x axis
            body.add_geom(
                name=f"{o['name']}_geom", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[size[0], size[1], 0],
                quat=_qaxis([0, 1, 0], math.pi / 2), **common,
            )
            o["_rest_z"], o["_extent"] = size[0], 0.8 * (size[0] + size[1])  # footprint is a slim oval, not a circle
        elif kind == "compound":
            # an object built from several simple parts (mug = cylinder + handle, keys = ring + blade ...). Each part:
            # {shape: box|cylinder|sphere|capsule, size: [...], pos: [x,y,z], euler_deg: [rx,ry,rz], rgba: [...], mass_share: f}
            # `size` of the object is its bounding half extents; `rest_z` the origin's height when it lies on the table.
            parts = o["parts"]
            total = sum(p.get("mass_share", 1.0) for p in parts)
            for i, part in enumerate(parts):
                shape = {"box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
                         "sphere": mujoco.mjtGeom.mjGEOM_SPHERE, "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE}[part["shape"]]
                psize = list(part["size"]) + [0.0] * (3 - len(part["size"]))
                body.add_geom(name=f"{o['name']}_geom" + (str(i) if i else ""), type=shape, size=psize,
                              pos=part.get("pos", [0, 0, 0]), quat=_euler_deg_to_quat(part.get("euler_deg", [0, 0, 0])),
                              **{**common, "rgba": part.get("rgba", o["rgba"]), "mass": o["mass"] * part.get("mass_share", 1.0) / total})
            o["_rest_z"], o["_extent"] = float(o["rest_z"]), math.hypot(size[0], size[1])
        elif kind == "mesh":
            self._add_scan(body, o)
        else:
            raise ValueError(f"unknown object kind {kind!r}")
        if o.get("rest_z") is not None:
            o["_rest_z"] = float(o["rest_z"])
        if o.get("tier", "A") != "A":
            o["_extent"] *= 0.8      # novel objects are long and thin: the circle around the footprint is too roomy (worst case a 6 mm gap)
        if o.get("visual"):
            self._add_visual(body, o)

    def _add_scan(self, body, o):
        """A scanned object (smartarm/sim/unseen.py): convex pieces for contact, the textured scan for the cameras. The body frame is the object lying at rest, its long
        side along x, the origin in the middle of its bounding box; `rest_quat` and `rest_shift` carry the scan's own axes into that frame."""
        spec, name, f, k = self._spec, o["name"], o["files"], float(o["scale"])
        pose = dict(pos=list(o["rest_shift"]), quat=list(o["rest_quat"]))
        def mesh(tag, file):
            # inertia "convex": the pieces are convex by construction, and tiny ones would otherwise be refused for their volume
            spec.add_mesh(name=f"{name}_{tag}", file=str(file), scale=[k, k, k], inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL if tag == "look" else mujoco.mjtMeshInertia.mjMESH_INERTIA_CONVEX)
            return f"{name}_{tag}"
        shares = o.get("hull_share") or [1.0 / len(f["hulls"])] * len(f["hulls"])
        for i, h in enumerate(f["hulls"]):
            body.add_geom(name=f"{name}_geom" + (str(i) if i else ""), type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh(f"hull{i}", h), mass=o["mass"] * shares[i],
                          friction=[0.8, 0.01, 0.001], group=3, rgba=o["rgba"], **pose)
        spec.add_texture(name=f"{name}_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, file=f["texture"])
        m = spec.add_material(name=f"{name}_mat")
        m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"{name}_tex"
        body.add_geom(name=f"{name}_visual", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh("look", f["look"]), material=f"{name}_mat", contype=0, conaffinity=0, density=0, group=1, **pose)
        o["_rest_z"], o["_extent"] = float(o["size"][2]), math.hypot(o["size"][0], o["size"][1])

    def _add_visual(self, body, o):
        """Look-only mesh over the physics shape: collisions, mass and the grasp stay those of the simple shape; the cameras
        see the textured mesh (and the segmentation/depth renders use it too). The physics geom moves to hidden group 3."""
        v, name = o["visual"], o["name"]
        if not (REPO_ROOT / v["mesh"]).exists() or not (REPO_ROOT / v["texture"]).exists():
            return   # asset not fetched yet (scripts/fetch_ycb.py): keep the plain coloured shape
        spec = self._spec
        mesh, tex, mat = f"{name}_vis_mesh", f"{name}_vis_tex", f"{name}_vis_mat"
        k = 1.0
        if o.get("chain"):   # same scale as the physics chain (S2 resizes objects)
            k = o["size"][0] / json.load(open(REPO_ROOT / o["chain"]))["radius"]
        spec.add_mesh(name=mesh, file=str(REPO_ROOT / v["mesh"]), scale=[k, k, k])
        spec.add_texture(name=tex, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(REPO_ROOT / v["texture"]))
        m = spec.add_material(name=mat)
        m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex
        for g in body.geoms:
            if g.name.startswith(f"{name}_geom"):
                g.group = 3
        body.add_geom(
            name=f"{name}_visual", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh, material=mat,
            contype=0, conaffinity=0, density=0, group=1,
        )

    # ---- reset / layout ------------------------------------------------------
    def reset(self, seed: int | None = None, names: list[str] | None = None) -> dict[str, Pose]:
        """Put the arm in its ready pose and scatter the objects. Same seed = same layout. `names`: only these objects go on the
        table (the rest are parked far away, like the trial scripts do); None = all."""
        sim = self.cfg["sim"]
        rng = np.random.default_rng(self._seed if seed is None else seed)
        mujoco.mj_resetData(self.model, self.data)
        self.resets += 1
        home = np.array(self.cfg["arm"]["home"], float)
        self.data.qpos[self.arm_qpos] = home
        self.data.ctrl[self.arm_act] = home * self.ctrl_scale
        for name, (x, y, yaw) in self._sample_layout(rng, names).items():
            o = self.object_cfg[name]
            adr = self.model.joint(f"{name}_free").qposadr[0]
            self.data.qpos[adr : adr + 3] = [x, y, o["_rest_z"] + 0.001]
            self.data.qpos[adr + 3 : adr + 7] = _qaxis([0, 0, 1], yaw)
        # unused objects go under the table, where no camera sees them (they used to lie on the floor at the edge of the overhead view)
        t = sim["table"]
        tx, ty = t["center"][0], t["center"][1]
        hx, hy = t["half_size"][0], t["half_size"][1]
        under_z = t["center"][2] - t["half_size"][2] - 0.10
        for i, name in enumerate(n for n in self.object_cfg if names is not None and n not in names):
            adr = self.model.joint(f"{name}_free").qposadr[0]
            gx, gy = i % 6, i // 6
            self.data.qpos[adr : adr + 3] = [tx + hx * (-0.6 + 0.24 * gx), ty + hy * (-0.6 + 0.3 * gy), under_z]
        mujoco.mj_forward(self.model, self.data)
        self.step(sim["settle_seconds"])
        return self.object_poses()

    def put_object(self, name: str, x: float, y: float, z: float | None = None, yaw: float = 0.0) -> None:
        """Teleport one object (zero velocity). Default height: resting on the table. Call `step` to let it settle."""
        o = self.object_cfg[name]
        adr = self.model.joint(f"{name}_free").qposadr[0]
        dof = self.model.joint(f"{name}_free").dofadr[0]
        self.data.qpos[adr : adr + 3] = [x, y, (o["_rest_z"] + 0.001) if z is None else z]
        self.data.qpos[adr + 3 : adr + 7] = _qaxis([0, 0, 1], yaw)
        self.data.qvel[dof : dof + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _sample_layout(self, rng, names: list[str] | None = None) -> dict[str, tuple[float, float, float]]:
        sp = self.cfg["sim"]["spawn"]
        ox, oy = sp["origin"]
        r0, r1 = sp["radius"]
        a0, a1 = (math.radians(a) for a in sp["azimuth_deg"])
        for _attempt in range(50):  # dense layouts occasionally jam: start over
            placed: list[tuple[float, float, float]] = []  # x, y, extent
            out = {}
            todo = [(n, c) for n, c in self.object_cfg.items() if names is None or n in names]
            if names is not None:        # big objects first: they are the hard ones to fit (the default six keep their old order and layouts)
                todo.sort(key=lambda nc: -nc[1]["_extent"])
            for name, o in todo:
                ext = o["_extent"]
                for _ in range(200):
                    r = math.sqrt(rng.uniform(r0**2, r1**2))  # uniform over area
                    az = rng.uniform(a0, a1)
                    x, y = ox + r * math.cos(az), oy + r * math.sin(az)
                    ok = all(
                        math.hypot(x - px, y - py) > ext + pe + sp["min_separation"] for px, py, pe in placed
                    )
                    for c in self.containers.values():
                        cr = c["inner_radius"] if c["shape"] == "circle" else float(np.hypot(*c["inner_half"]))
                        if math.hypot(x - c["center"][0], y - c["center"][1]) < cr + ext + sp["container_margin"]:
                            ok = False
                    if ok:
                        placed.append((x, y, ext))
                        out[name] = (x, y, rng.uniform(-math.pi, math.pi))
                        break
                else:
                    break  # could not place this object
            else:
                return out
        raise RuntimeError("could not find a collision-free layout: enlarge the spawn region")

    # ---- stepping ------------------------------------------------------------
    def step(self, seconds: float) -> None:
        n = max(1, round(seconds / self.model.opt.timestep))
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)

    # ---- ground truth (simulation only; real-world code must use perception) -----
    def object_poses(self) -> dict[str, Pose]:
        out = {}
        for name in self.object_cfg:
            b = self.model.body(f"obj_{name}").id
            out[name] = Pose(self.data.xpos[b].copy(), self.data.xquat[b].copy())
        return out

    def is_in_container(self, obj: str, container: str) -> bool:
        c = self.containers[container]
        p = self.object_poses()[obj].position
        d = p[:2] - c["center"]
        inside = (
            np.hypot(*d) < c["inner_radius"]
            if c["shape"] == "circle"
            else bool(np.all(np.abs(d) < c["inner_half"]))
        )
        return bool(inside and c["floor_z"] - 0.005 < p[2] < c["rim_z"] + 0.03)

    def tidy_state(self) -> dict[str, bool]:
        """For each object: is it in the container the task wants it in?"""
        return {n: (self.is_in_container(n, o["goal"]) if o.get("goal") else not any(self.is_in_container(n, c) for c in self.containers))
                for n, o in self.object_cfg.items()}

    # ---- cameras -------------------------------------------------------------
    def _renderer(self, h: int, w: int) -> mujoco.Renderer:
        if (h, w) not in self._renderers:
            self._renderers[(h, w)] = mujoco.Renderer(self.model, h, w)
        return self._renderers[(h, w)]

    def render(self, camera: str, depth: bool = False) -> CameraFrame:
        c = self.cfg["sim"]["cameras"][camera]
        w, h = c["width"], c["height"]
        r = self._renderer(h, w)
        r.update_scene(self.data, camera=camera)
        rgb = r.render().copy()
        d = None
        if depth:
            r.enable_depth_rendering()
            r.update_scene(self.data, camera=camera)
            d = r.render().astype(np.float32).copy()
            r.disable_depth_rendering()
        fy = (h / 2) / math.tan(math.radians(self.model.cam_fovy[self.model.camera(camera).id]) / 2)
        K = np.array([[fy, 0, w / 2], [0, fy, h / 2], [0, 0, 1]])
        return CameraFrame(rgb=rgb, depth=d, intrinsics=K, timestamp=float(self.data.time))

    def render_sharp(self, camera: str) -> np.ndarray:
        """The colour picture in twice the pixels each way (the D435i's colour camera has them too), for a vision model."""
        c = self.cfg["sim"]["cameras"][camera]
        r = self._renderer(2 * c["height"], 2 * c["width"])
        r.update_scene(self.data, camera=camera)
        return r.render().copy()

    def render_masks(self, camera: str) -> dict[str, np.ndarray]:
        """Visible pixels of each object from `camera`, from the simulator's own labels (what a perfect segmenter would give).
        Simulation only: real perception must get masks from a detector."""
        c = self.cfg["sim"]["cameras"][camera]
        r = self._renderer(c["height"], c["width"])
        r.update_scene(self.data, camera=camera)
        r.enable_segmentation_rendering()
        seg = r.render().copy()
        r.disable_segmentation_rendering()
        geom = seg[..., 0]
        valid = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        body_of = np.where(valid, self.model.geom_bodyid[np.clip(geom, 0, self.model.ngeom - 1)], -1)
        return {n: body_of == self.model.body(f"obj_{n}").id for n in self.object_cfg}

    def render_container_masks(self, camera: str) -> dict[str, np.ndarray]:
        """Visible pixels of each container (its floor and walls, geoms named '<container>_...') from `camera`, from the simulator's labels.
        The destination mark of a place episode (smartarm.marking); on the real arm the containers are fixtures with known outlines."""
        c = self.cfg["sim"]["cameras"][camera]
        r = self._renderer(c["height"], c["width"])
        r.update_scene(self.data, camera=camera)
        r.enable_segmentation_rendering()
        seg = r.render().copy()
        r.disable_segmentation_rendering()
        geom = np.clip(seg[..., 0], 0, self.model.ngeom - 1)
        valid = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        out = {}
        for name in self.containers:
            ids = [g for g in range(self.model.ngeom) if (self.model.geom(g).name or "").startswith(f"{name}_")]
            out[name] = valid & np.isin(geom, ids)
        return out

    def render_arm_mask(self, camera: str) -> np.ndarray:
        """Pixels covered by the arm at its current joint state (every geom of the arm's kinematic tree). On the real arm the same
        mask comes from rendering the arm model at the measured joint angles; the joint angles are known there too."""
        c = self.cfg["sim"]["cameras"][camera]
        r = self._renderer(c["height"], c["width"])
        r.update_scene(self.data, camera=camera)
        r.enable_segmentation_rendering()
        seg = r.render().copy()
        r.disable_segmentation_rendering()
        geom = np.clip(seg[..., 0], 0, self.model.ngeom - 1)
        valid = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        m = self.model
        arm_root = m.body_rootid[m.jnt_bodyid[m.joint(self.joint_names[0]).id]]
        return valid & (m.body_rootid[m.geom_bodyid[geom]] == arm_root)

    def render_without_objects(self, camera: str, depth: bool = False) -> CameraFrame:
        """The scene as the camera would see it with every object lifted off the table: the 'empty table' reference image.
        Nothing is stepped; the objects are parked under the table for one render and put back."""
        qpos = self.data.qpos.copy()
        for n in self.object_cfg:
            adr = self.model.joint(f"{n}_free").qposadr[0]
            self.data.qpos[adr:adr + 7] = [0.2, 0.0, -3.0, 1, 0, 0, 0]
        mujoco.mj_forward(self.model, self.data)
        try:
            return self.render(camera, depth=depth)
        finally:
            self.data.qpos[:] = qpos
            mujoco.mj_forward(self.model, self.data)

    def camera_pose(self, camera: str) -> tuple[np.ndarray, np.ndarray]:
        """(position, 3x3 rotation) of a camera in the world frame; the 'calibration' of a sim camera."""
        i = self.model.camera(camera).id
        return self.data.cam_xpos[i].copy(), self.data.cam_xmat[i].reshape(3, 3).copy()

    def close(self) -> None:
        for r in self._renderers.values():
            r.close()
        self._renderers.clear()
