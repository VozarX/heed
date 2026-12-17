"""Download the YCB scans for the novel-object suite (CC BY 4.0) from Hugging Face into assets/_raw/<name>/dl and print each mesh's
native bounding box, so the converter (scripts/prepare_visual_asset.py) can be given the right 'up' axis.

    python3 -m scripts.fetch_novel_meshes      # needs huggingface_hub and internet access to huggingface.co (run it on your own machine)

Source: dataset ll4ma-lab/ycb-fixed-meshes (copies of the YCB Object and Model Set, https://www.ycbbenchmarks.com).
Objects: mug <- 025_mug, can <- 005_tomato_soup_can-1, marker <- 040_large_marker, lemon <- 014_lemon, keys <- 039_key,
snack_box <- 008_pudding_box.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = "ll4ma-lab/ycb-fixed-meshes"
OBJECTS = {"mug": "025_mug", "can": "005_tomato_soup_can-1", "marker": "040_large_marker", "lemon": "014_lemon",
           "keys": "039_key", "snack_box": "008_pudding_box"}


def main() -> None:
    from huggingface_hub import hf_hub_download

    for name, folder in OBJECTS.items():
        raw = ROOT / "assets" / "_raw" / name
        raw.mkdir(parents=True, exist_ok=True)
        try:
            obj = hf_hub_download(REPO, f"{folder}/google_16k/textured.obj", repo_type="dataset", local_dir=str(raw / "dl"))
            tex = hf_hub_download(REPO, f"{folder}/google_16k/texture_map.png", repo_type="dataset", local_dir=str(raw / "dl"))
        except Exception as e:                       # noqa: BLE001  (report and go on with the others)
            print(f"{name:10s} {folder}: FAILED {type(e).__name__}: {str(e)[:150]}")
            continue
        v = np.array([[float(x) for x in line.split()[1:4]] for line in open(obj) if line.startswith("v ")])
        ext = v.max(0) - v.min(0)
        print(f"{name:10s} {folder}: {len(v)} vertices, native extents x {1000*ext[0]:.0f} y {1000*ext[1]:.0f} z {1000*ext[2]:.0f} mm "
              f"(centre {np.round(v.mean(0)*1000).astype(int).tolist()}), texture {Path(tex).stat().st_size // 1024} kB")


if __name__ == "__main__":
    main()
