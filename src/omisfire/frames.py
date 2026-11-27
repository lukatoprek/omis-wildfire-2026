"""The two fixed map frames, and conversion from coordinates to frame pixels.

Both frames are in EPSG:32633 (UTM 33N), centred on the computed fire reference point, with a
2:1 aspect. Python does all projection; the website only ever sees frame pixel coordinates
(x to the right, y down, origin at the top-left corner).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rasterio.transform import Affine

from .config import FramesConfig, FrameSpec
from .geo import lonlat_to_xy


@dataclass(frozen=True)
class Frame:
    name: str
    crs: str
    center_x: float     # metres, easting
    center_y: float     # metres, northing
    width_m: float
    height_m: float
    res_m: float        # metres per frame pixel

    @property
    def left(self) -> float:
        return self.center_x - self.width_m / 2

    @property
    def right(self) -> float:
        return self.center_x + self.width_m / 2

    @property
    def top(self) -> float:
        return self.center_y + self.height_m / 2

    @property
    def bottom(self) -> float:
        return self.center_y - self.height_m / 2

    @property
    def width_px(self) -> int:
        return round(self.width_m / self.res_m)

    @property
    def height_px(self) -> int:
        return round(self.height_m / self.res_m)

    def grid(self, res_m: float | None = None) -> tuple[Affine, tuple[int, int]]:
        """Affine transform and (rows, cols) shape of a raster covering the frame at res_m."""
        res = res_m or self.res_m
        shape = (round(self.height_m / res), round(self.width_m / res))
        return Affine(res, 0.0, self.left, 0.0, -res, self.top), shape

    def xy_to_px(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        """Easting/northing (metres) to frame pixel coordinates (column, row) as floats."""
        col = (np.asarray(x, dtype=float) - self.left) / self.res_m
        row = (self.top - np.asarray(y, dtype=float)) / self.res_m
        return col, row

    def lonlat_to_px(self, lon, lat) -> tuple[np.ndarray, np.ndarray]:
        return self.xy_to_px(*lonlat_to_xy(lon, lat, self.crs))

    def bounds_m(self) -> list[float]:
        return [self.left, self.bottom, self.right, self.top]


def make_frame(name: str, spec: FrameSpec, crs: str, center_x: float, center_y: float) -> Frame:
    return Frame(name, crs, center_x, center_y, spec.width_km * 1000, spec.height_km * 1000, spec.res_m)


def make_frames(cfg: FramesConfig, ref_lat: float, ref_lon: float) -> dict[str, Frame]:
    """Both frames, centred on the reference point snapped to the Sentinel-2 20 m grid.

    Snapping keeps the local frame's edges on the Sentinel-2 pixel grid, so the 10 m and 20 m
    bands are read without resampling.
    """
    x, y = lonlat_to_xy(ref_lon, ref_lat, cfg.crs)
    cx = round(float(x) / cfg.snap_m) * cfg.snap_m
    cy = round(float(y) / cfg.snap_m) * cfg.snap_m
    return {
        "local": make_frame("local", cfg.local, cfg.crs, cx, cy),
        "regional": make_frame("regional", cfg.regional, cfg.crs, cx, cy),
    }


def local_in_regional(local: Frame, regional: Frame) -> dict[str, float]:
    """Rectangle of the local frame inside the regional frame, in regional pixels."""
    x, y = regional.xy_to_px(local.left, local.top)
    return {"x": round(float(x), 1), "y": round(float(y), 1),
            "w": round(local.width_m / regional.res_m, 1), "h": round(local.height_m / regional.res_m, 1)}
