"""Sentinel-5P TROPOMI carbon monoxide (L2__CO___): quality filter, footprints and background.

- The stripe-corrected column 'carbonmonoxide_total_column_corrected' is used.
- Only pixels with qa_value strictly above the configured threshold (0.5) are kept.
- The background is the median of good pixels in a 150-400 km ring around the fire; its spread
  is the robust sigma (1.4826 x MAD), which is not pulled up by plumes elsewhere in the ring.
- Pixel footprints are the four corners in PRODUCT/SUPPORT_DATA/GEOLOCATIONS/{latitude,longitude}_bounds.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import netCDF4
import numpy as np

from .config import S5PConfig
from .geo import haversine_km, robust_sigma

MOL_M2_TO_1E18_MOLEC_CM2 = 6.02214076e23 / 1e4 / 1e18  # mol/m2 -> 10^18 molecules/cm2
GEOLOCATIONS = "PRODUCT/SUPPORT_DATA/GEOLOCATIONS"


@dataclass
class COPass:
    """One CO orbit file, reduced to the good-quality pixels and the statistics around the fire."""
    product_id: str
    role: str
    overpass: datetime | None      # time of the scanline nearest the fire
    nearest_km: float
    ground_pixel: int
    n_ground_pixels: int
    lat: np.ndarray                # good pixels only, 1-D
    lon: np.ndarray
    lat_corners: np.ndarray        # (n, 4)
    lon_corners: np.ndarray
    co: np.ndarray                 # 10^18 molecules/cm2
    background_median: float
    sigma: float
    local_median: float
    local_max: float
    n_local: int
    n_background: int

    @property
    def enhancement(self) -> np.ndarray:
        """Per-pixel CO above the regional background median."""
        return self.co - self.background_median

    @property
    def local_enhancement(self) -> float:
        return self.local_median - self.background_median

    @property
    def z(self) -> float:
        return self.local_enhancement / self.sigma if self.sigma > 0 else float("nan")



def to_float(var) -> np.ndarray:
    return np.ma.filled(np.ma.asarray(var[:], dtype=float), np.nan)


def quality_mask(qa: np.ndarray, co: np.ndarray, qa_min: float) -> np.ndarray:
    """Pixels to keep: qa_value strictly above qa_min and a finite CO value."""
    return (qa > qa_min) & np.isfinite(co)


def read_co(path: Path, cfg: S5PConfig) -> dict[str, np.ndarray | str | None]:
    """Read the arrays this project needs from one CO file (first time step only)."""
    with netCDF4.Dataset(path) as ds:
        product = ds["PRODUCT"]
        if cfg.co_variable not in product.variables:
            raise KeyError(f"{path.name}: variable {cfg.co_variable} not found in PRODUCT")
        geo = ds[GEOLOCATIONS]
        return {
            "lat": to_float(product["latitude"])[0],
            "lon": to_float(product["longitude"])[0],
            "co": to_float(product[cfg.co_variable])[0] * MOL_M2_TO_1E18_MOLEC_CM2,
            "qa": to_float(product["qa_value"])[0],
            "lat_corners": to_float(geo["latitude_bounds"])[0],
            "lon_corners": to_float(geo["longitude_bounds"])[0],
            "time_utc": np.asarray(product["time_utc"][0]),
            "variable": cfg.co_variable,
        }


def analyse(product_id: str, role: str, arrays: dict, ref_lat: float, ref_lon: float,
            cfg: S5PConfig) -> COPass:
    """Background statistics and local enhancement around (ref_lat, ref_lon)."""
    lat, lon, co, qa = arrays["lat"], arrays["lon"], arrays["co"], arrays["qa"]
    dist = haversine_km(ref_lat, ref_lon, lat, lon)
    scanline, ground_pixel = np.unravel_index(np.nanargmin(dist), dist.shape)
    stamp = str(arrays["time_utc"][scanline]) if arrays["time_utc"] is not None else ""
    overpass = datetime.fromisoformat(stamp.replace("Z", "+00:00")) if stamp else None

    good = quality_mask(qa, co, cfg.qa_min)
    ring = good & (dist >= cfg.background_inner_km) & (dist <= cfg.background_outer_km)
    local = good & (dist <= cfg.local_radius_km)
    keep = good & (dist <= cfg.background_outer_km)
    return COPass(
        product_id=product_id,
        role=role,
        overpass=overpass,
        nearest_km=float(dist[scanline, ground_pixel]),
        ground_pixel=int(ground_pixel),
        n_ground_pixels=int(lat.shape[1]),
        lat=lat[keep], lon=lon[keep],
        lat_corners=arrays["lat_corners"][keep], lon_corners=arrays["lon_corners"][keep],
        co=co[keep],
        background_median=float(np.median(co[ring])) if ring.any() else float("nan"),
        sigma=robust_sigma(co[ring]),
        local_median=float(np.median(co[local])) if local.any() else float("nan"),
        local_max=float(np.max(co[local])) if local.any() else float("nan"),
        n_local=int(local.sum()),
        n_background=int(ring.sum()),
    )


def process_sentinel5p(raw_dir: Path, cfg: S5PConfig, ref_lat: float, ref_lon: float) -> list[COPass]:
    passes = []
    for product in cfg.products:
        path = raw_dir / f"{product.id}.nc"
        if not path.exists():
            raise FileNotFoundError(f"Sentinel-5P product not found: {path}")
        passes.append(analyse(product.id, product.role, read_co(path, cfg), ref_lat, ref_lon, cfg))
    return passes
