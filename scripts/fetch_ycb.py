"""Download the YCB apple and orange scans (CC BY 4.0) from Hugging Face and turn them into visual-only simulator assets.

    python3 -m scripts.fetch_ycb            # needs huggingface_hub (comes with transformers) and internet access to huggingface.co

Source: dataset ll4ma-lab/ycb-fixed-meshes (copies of the YCB Object and Model Set, https://www.ycbbenchmarks.com).
Raw files go to assets/_raw/<name>/ (not committed), converted assets to assets/visuals/<name>/ (committed). The banana comes
with the repository already (see assets/visuals/SOURCES.md).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "ll4ma-lab/ycb-fixed-meshes"
# name -> (folder in the dataset, average side in m (the physics sphere's diameter), physics sphere radius in m)
OBJECTS = {"apple": ("013_apple", 0.045, 0.0225), "orange": ("017_orange", 0.050, 0.025)}


def main() -> None:
    from huggingface_hub import hf_hub_download

    for name, (folder, length, rest_z) in OBJECTS.items():
        raw = ROOT / "assets" / "_raw" / name
        raw.mkdir(parents=True, exist_ok=True)
        files = {}
        for fn in ("textured.obj", "texture_map.png"):
            files[fn] = hf_hub_download(REPO, f"{folder}/google_16k/{fn}", repo_type="dataset", local_dir=str(raw / "dl"))
            print("downloaded", files[fn])
        subprocess.run(
            [sys.executable, "-m", "scripts.prepare_visual_asset", name, "--obj", files["textured.obj"], "--texture", files["texture_map.png"],
             "--length", str(length), "--rest-z", str(rest_z), "--round"],
            cwd=ROOT, check=True,
        )


if __name__ == "__main__":
    main()
