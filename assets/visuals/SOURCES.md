# Visual assets (look-only meshes drawn over the simulator's physics shapes)

Physics (collisions, mass, grasping) always uses the simple sphere / box / capsule from `configs/default.yaml`; these meshes
only change what the cameras see. Converted by `scripts/prepare_visual_asset.py` (axes aligned, scaled to the physics shape,
texture downsized to 1024 px). The banana's physics shape is a 3-capsule chain along the scan's own curve (`banana/chain.json`).

All meshes are from the **Yale-CMU-Berkeley (YCB) Object and Model Set**, licensed **CC BY 4.0**
(https://creativecommons.org/licenses/by/4.0/) - attribution required:

> Calli, B., Singh, A., Walsman, A., Srinivasa, S., Abbeel, P., Dollar, A. M. "The YCB Object and Model Set: Towards Common
> Benchmarks for Manipulation Research", ICAR 2015. https://www.ycbbenchmarks.com

| asset | YCB object | obtained from | changes |
|---|---|---|---|
| banana | 011_banana | github.com/eleramp/pybullet-object-models (`YcbBanana/textured_simple_reoriented.obj`) | rotated, scaled to 98 mm, texture 1024 px |
| apple | 013_apple | huggingface.co/datasets/ll4ma-lab/ycb-fixed-meshes (`013_apple/google_16k`), via `scripts/fetch_ycb.py` | rotated, scaled to 45 mm average side, texture 1024 px |
| orange | 017_orange | same, `017_orange/google_16k` | rotated, scaled to 50 mm average side, texture 1024 px |

## Novel-object suite (YCB, CC BY 4.0, same attribution as above)

Fetched with `scripts/fetch_novel_meshes.py`, converted with `scripts/prepare_novel_assets.py` (z-up kept, turned about z, scaled down to what the gripper can hold, texture 1024 px). Look-only: physics stays the simple shapes in `configs/novel_objects.yaml`.

| asset | YCB object | obtained from | scale |
|---|---|---|---|
| mug | 025_mug | huggingface.co/datasets/ll4ma-lab/ycb-fixed-meshes (`025_mug/google_16k`) | 0.69 (to 56 mm tall) |
| can | 005_tomato_soup_can-1 | same | 0.69 (to 70 mm tall) |
| marker | 040_large_marker | same | 0.83 (to 100 mm long) |
| lemon | 014_lemon | same | 0.69 (to 40 mm average side) |
| snack_box | 008_pudding_box | same | 0.58 (to 70 mm long) |

No scan is used for card, notepad and cloth. The personal items (phone, keys, wallet, glasses, earbuds case) are built by `scripts/make_personal_items.py` from boxes, cylinders and rings with textures painted in code (original work, same licence as the repo); the dataset's `039_key` only has a tsdf folder, no mesh.
