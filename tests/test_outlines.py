"""Outlines from one colour picture (perception/outlines.py)."""
import numpy as np

from smartarm.perception.outlines import TableColour, join

H, W = 120, 160


def table():
    """A wooden table that gets darker to one side, seen flat."""
    v, u = np.mgrid[0:H, 0:W]
    light = 1.0 - 0.25 * u / W - 0.1 * v / H
    return np.random.default_rng(0).normal(0, 1.0, (H, W, 3)) + np.array([228.0, 207, 169]) * light[..., None], np.zeros((H, W))


def box(r, c, h=12, w=20):
    m = np.zeros((H, W), bool)
    m[r:r + h, c:c + w] = True
    return m


NONE = np.zeros((H, W), bool)


def test_a_flat_card_is_found_and_the_bare_table_gives_nothing():
    rgb, z = table()
    assert TableColour()(rgb, z, NONE) == []
    card = box(40, 60)
    rgb[card] = (60, 90, 160)
    masks = TableColour()(rgb, z, NONE)
    assert len(masks) == 1 and (masks[0] & card).sum() / (masks[0] | card).sum() > 0.95


def test_a_shadow_is_no_object_but_a_raised_thing_of_the_same_colour_is():
    rgb, z = table()
    m = box(40, 60)
    rgb[m] *= 0.45
    assert TableColour()(rgb, z, NONE) == []
    z[m] = 0.004 + np.random.default_rng(1).normal(0, 0.002, m.sum())
    assert len(TableColour()(rgb, z, NONE)) == 1


def test_the_floor_beside_the_table_does_not_count_as_table():
    rgb, z = table()
    rgb[:, :30], z[:, :30] = (95, 100, 108), -0.7
    card = box(40, 60)
    rgb[card] = (200, 160, 150)
    masks = TableColour()(rgb, z, NONE)
    assert len(masks) == 1 and (masks[0] & card).any()


def test_parts_joined_by_flat_material_are_one_thing_and_touching_things_stay_two():
    bowl, handle, neck = box(40, 40, 12, 14), box(44, 62, 4, 30), box(45, 54, 2, 8)
    got = join([bowl, handle], [bowl | handle | neck], 8)
    assert len(got) == 1 and got[0][0].sum() == (bowl | handle | neck).sum()
    a, b = box(40, 40, 12, 14), box(40, 55, 12, 14)                 # one pixel apart
    got = join([a, b], [box(40, 40, 12, 29)], 8)
    assert len(got) == 2 and all(m.sum() >= 12 * 14 for m, _ in got)


def test_a_flat_thing_must_be_large_enough_and_depth_alone_still_counts():
    assert [s for _, s in join([box(10, 10)], [box(60, 60, 2, 3)], 8)] == [{"depth"}]
    assert [s for _, s in join([], [box(60, 60, 4, 4)], 8)] == [{"rgb"}]
