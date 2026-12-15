import mujoco
import pytest

from smartarm.sim.world import SimWorld


@pytest.fixture(scope="module")
def world():
    w = SimWorld()
    yield w
    w.close()


@pytest.fixture(scope="module")
def can_render(world):
    try:
        mujoco.Renderer(world.model, 32, 32).close()
    except Exception as e:  # no OpenGL available (headless box without EGL/xvfb)
        pytest.skip(f"offscreen rendering unavailable: {e}")
