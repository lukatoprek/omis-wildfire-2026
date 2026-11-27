import pytest

from omisfire.config import load_config
from omisfire.frames import local_in_regional, make_frames

CFG = load_config()
FRAMES = make_frames(CFG.frames, 43.4233, 16.7715)


def test_frame_centre_maps_to_centre_pixel():
    local = FRAMES["local"]
    x, y = local.xy_to_px(local.center_x, local.center_y)
    assert (float(x), float(y)) == (local.width_px / 2, local.height_px / 2)


def test_one_km_east_is_100_pixels_right_in_local_frame():
    local = FRAMES["local"]
    x0, y0 = local.xy_to_px(local.center_x, local.center_y)
    x1, y1 = local.xy_to_px(local.center_x + 1000, local.center_y)
    assert float(x1 - x0) == pytest.approx(100.0)
    assert float(y1 - y0) == pytest.approx(0.0)


def test_frames_are_two_to_one_and_share_a_centre():
    for frame in FRAMES.values():
        assert frame.width_px == 2 * frame.height_px
    rect = local_in_regional(FRAMES["local"], FRAMES["regional"])
    assert rect["x"] + rect["w"] / 2 == FRAMES["regional"].width_px / 2
    assert rect["y"] + rect["h"] / 2 == FRAMES["regional"].height_px / 2
