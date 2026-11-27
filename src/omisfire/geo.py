"""Small geometry helpers shared by the sensor modules."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from pyproj import Transformer

EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance in km; works element-wise on numpy arrays."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


@lru_cache(maxsize=8)
def _to_projected(crs: str) -> Transformer:
    return Transformer.from_crs("EPSG:4326", crs, always_xy=True)


@lru_cache(maxsize=8)
def _to_lonlat(crs: str) -> Transformer:
    return Transformer.from_crs(crs, "EPSG:4326", always_xy=True)


def lonlat_to_xy(lon, lat, crs: str) -> tuple[np.ndarray, np.ndarray]:
    """Longitude/latitude (WGS84) to easting/northing in metres in the given projected CRS."""
    x, y = _to_projected(crs).transform(np.asarray(lon, dtype=float), np.asarray(lat, dtype=float))
    return np.asarray(x), np.asarray(y)


def xy_to_lonlat(x, y, crs: str) -> tuple[np.ndarray, np.ndarray]:
    """Easting/northing in metres back to longitude/latitude."""
    lon, lat = _to_lonlat(crs).transform(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    return np.asarray(lon), np.asarray(lat)


def robust_sigma(values: np.ndarray) -> float:
    """Robust standard deviation, 1.4826 x median absolute deviation. NaNs are ignored."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(v - np.median(v))))
