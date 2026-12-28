"""Download the scans of the unseen-objects test to assets/unseen (about 0.5 GB, not in git). Needs git and access to github.com. Safe to run again.

    python3 scripts/fetch_unseen.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartarm.sim.unseen import ASSETS, files_of, load_list  # noqa: E402

REPOS = {"gso": ("https://github.com/kevinzakka/mujoco_scanned_objects", "models"), "ycb": ("https://github.com/elpis-lab/ycb_dataset", "ycb")}
KEEP = ("model.obj", "texture.png", "model_collision_*.obj", "textured.obj", "texture_map.png", "textured_coacd_*.stl")


def complete(o: dict) -> bool:
    look, texture, hulls = files_of(o)
    return look.exists() and texture.exists() and len(hulls) == len(o["hull_share"])


def main() -> None:
    objects = load_list()
    for src, (url, folder) in REPOS.items():
        todo = [o for o in objects if o["src"] == src and not complete(o)]
        print(f"{src}: {len(todo)} to download", flush=True)
        if not todo:
            continue
        with tempfile.TemporaryDirectory() as tmp:             # in the Linux home of WSL: thousands of small files are slow on /mnt/c
            subprocess.run(["git", "clone", "--quiet", "--depth", "1", "--filter=blob:none", "--no-checkout", url, tmp], check=True)
            subprocess.run(["git", "-C", tmp, "sparse-checkout", "set", "--no-cone", *[f"/{folder}/{o['source_name']}/" for o in todo]], check=True)
            subprocess.run(["git", "-C", tmp, "checkout", "--quiet"], check=True)
            for o in todo:
                d = ASSETS / src / o["source_name"]
                d.mkdir(parents=True, exist_ok=True)
                for pattern in KEEP:
                    for f in (Path(tmp) / folder / o["source_name"]).glob(pattern):
                        shutil.copyfile(f, d / f.name)
    missing = [o["name"] for o in objects if not complete(o)]
    print("missing: " + ", ".join(missing) if missing else f"all {len(objects)} objects are in {ASSETS}")


if __name__ == "__main__":
    main()
