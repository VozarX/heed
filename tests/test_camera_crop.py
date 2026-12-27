"""Row 3.2c: overhead crop, container masks for the place mark, unused objects parked out of view."""
import numpy as np
import pytest

from smartarm.camera_crop import view, workspace_box
from smartarm.config import load_config, with_preset
from smartarm.sim.world import SimWorld


def test_view_crops_and_resizes_only_when_configured():
    img = np.zeros((480, 640, 3), np.uint8)
    img[200, 300] = 255
    assert view(img, {}, 0.5).shape == (240, 320, 3)
    cfg = {"crop": [94, 118, 552, 460], "crop_size": [448, 336]}
    assert view(img, cfg, 0.5).shape == (336, 448, 3)
    assert view(img, cfg, 0.5, use_crop=False).shape == (240, 320, 3)


@pytest.fixture(scope="module")
def worlds():
    return [SimWorld(with_preset(load_config(arm="ur5e"), p)) for p in ("default", "wide")]


def test_config_box_holds_the_work_area_of_both_presets(worlds):
    box = workspace_box(worlds)
    x0, y0, x1, y1 = load_config(arm="ur5e")["sim"]["cameras"]["overhead"]["crop"]
    assert x0 <= box[0] and y0 <= box[1] and x1 >= box[2] and y1 >= box[3]


def test_container_masks_and_parked_objects(worlds):
    w = worlds[0]
    names = list(w.object_cfg)[:3]
    w.reset(2000, names=names)
    cm = w.render_container_masks("overhead")
    assert set(cm) == set(w.containers) and all(m.sum() > 200 for m in cm.values())
    om = w.render_masks("overhead")
    assert all(om[n].sum() == 0 for n in w.object_cfg if n not in names)      # parked under the table: invisible
    assert all(om[n].sum() > 0 for n in names)
