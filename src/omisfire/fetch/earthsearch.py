"""Sentinel-2 L2A from Element84 Earth Search: STAC items and windowed reads of public COGs.

Only the pixels inside each map frame are read. Regional imagery is read from the COG overviews
at the target resolution, so a whole 110 km tile costs a few hundred kilobytes.

Reflectance scaling is taken from each band asset's 'raster:bands' metadata. In the
sentinel-2-c1-l2a collection the BOA offset is NOT applied to the stored values
(scale 0.0001, offset -0.1), unlike the legacy sentinel-2-l2a collection, which is never used here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window, from_bounds

from ..config import S2Config
from ..frames import Frame

GDAL_OPTIONS = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif"}
BAND_ASSETS = {"B8A": "nir08", "B12": "swir22", "SCL": "scl"}
TCI_ASSET = "visual"


def get_item(cfg: S2Config, item_id: str, cache_dir: Path) -> dict:
    """STAC item JSON for item_id, cached on disk after the first request."""
    cache = cache_dir / f"{item_id}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    url = f"{cfg.stac_url}/collections/{cfg.collection}/items/{item_id}"
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    item = response.json()
    if item.get("collection") != cfg.collection:
        raise ValueError(f"{item_id} is in collection {item.get('collection')}, expected {cfg.collection}")
    if item["properties"].get("earthsearch:boa_offset_applied"):
        raise ValueError(f"{item_id}: BOA offset already applied; this pipeline expects raw c1-l2a values")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(item, indent=1), encoding="utf-8")
    return item


def scale_offset(item: dict, asset: str) -> tuple[float, float]:
    """Reflectance = DN x scale + offset, from the asset's raster:bands metadata."""
    band = item["assets"][asset]["raster:bands"][0]
    return float(band["scale"]), float(band["offset"])


def read_to_grid(href: str, dst_transform, dst_shape: tuple[int, int], dst_crs: str,
                 resampling: Resampling, nodata: float = 0) -> np.ndarray:
    """Read the part of a (remote) raster that covers a target grid and resample it onto that grid.

    Returns an array of shape (bands, rows, cols). Cells outside the source are 'nodata'.
    """
    rows, cols = dst_shape
    dst_res = dst_transform.a
    left, top = dst_transform.c, dst_transform.f
    right, bottom = left + cols * dst_res, top - rows * dst_res
    with rasterio.Env(**GDAL_OPTIONS), rasterio.open(href) as src:
        bounds = transform_bounds(dst_crs, src.crs, left, bottom, right, top)
        window = from_bounds(*bounds, transform=src.transform)
        window = window.round_offsets().round_lengths()
        full = Window(0, 0, src.width, src.height)
        try:
            window = window.intersection(full)
        except rasterio.errors.WindowError:
            return np.full((src.count, rows, cols), nodata, dtype=src.dtypes[0])
        # Ask for roughly the target resolution so GDAL reads from the COG overviews when coarser.
        factor = max(1.0, dst_res / src.res[0])
        out_shape = (src.count, max(1, round(window.height / factor)), max(1, round(window.width / factor)))
        data = src.read(window=window, out_shape=out_shape, resampling=resampling)
        win_transform = src.window_transform(window) * rasterio.Affine.scale(window.width / out_shape[2],
                                                                            window.height / out_shape[1])
        destination = np.full((src.count, rows, cols), nodata, dtype=data.dtype)
        reproject(data, destination, src_transform=win_transform, src_crs=src.crs, src_nodata=nodata,
                  dst_transform=dst_transform, dst_crs=dst_crs, dst_nodata=nodata, resampling=resampling)
    return destination


def cached_on_grid(path: Path, transform, shape: tuple[int, int]) -> bool:
    """True if a cached GeoTIFF exists and lies exactly on the requested grid (the frame may have moved)."""
    if not path.exists():
        return False
    with rasterio.open(path) as src:
        return src.transform.almost_equals(transform) and (src.height, src.width) == tuple(shape)


def write_geotiff(path: Path, data: np.ndarray, transform, crs: str, nodata: float = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {"driver": "GTiff", "height": data.shape[1], "width": data.shape[2], "count": data.shape[0],
               "dtype": data.dtype, "crs": crs, "transform": transform, "nodata": nodata, "compress": "deflate"}
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)


def fetch_local(cfg: S2Config, local: Frame, out_dir: Path) -> None:
    """B8A, B12, SCL (20 m) and true colour (10 m) for each local-frame date."""
    items_dir = out_dir / "items"
    grid20, shape20 = local.grid(20.0)
    grid10, shape10 = local.grid(local.res_m)
    for entry in cfg.local:
        item = get_item(cfg, entry.id, items_dir)
        for band, asset in BAND_ASSETS.items():
            target = out_dir / f"{entry.id}_{band}.tif"
            if cached_on_grid(target, grid20, shape20):
                continue
            resampling = Resampling.nearest
            data = read_to_grid(item["assets"][asset]["href"], grid20, shape20, local.crs, resampling)
            write_geotiff(target, data, grid20, local.crs)
            print(f"  wrote {target.name}")
        target = out_dir / f"{entry.id}_TCI.tif"
        if not cached_on_grid(target, grid10, shape10):
            data = read_to_grid(item["assets"][TCI_ASSET]["href"], grid10, shape10, local.crs, Resampling.bilinear)
            write_geotiff(target, data, grid10, local.crs)
            print(f"  wrote {target.name}")


def edge_distance_weight(item: dict, transform, shape: tuple[int, int]) -> np.ndarray:
    """Distance (m) from each grid cell centre to the nearest edge of the tile footprint, 0 outside.

    Used to feather the overlaps between neighbouring tiles. Sen2Cor corrects each tile on its own,
    so tone over dark water differs slightly from tile to tile; a cross-fade over the roughly 10 km
    overlap hides the step that a hard cut would show.
    """
    asset = item["assets"][TCI_ASSET]
    a, _, left, _, e, top = asset["proj:transform"][:6]
    rows, cols = asset["proj:shape"]
    right, bottom = left + cols * a, top + rows * e
    x = transform.c + (np.arange(shape[1]) + 0.5) * transform.a
    y = transform.f + (np.arange(shape[0]) + 0.5) * transform.e
    dx = np.minimum(x - left, right - x)
    dy = np.minimum(top - y, y - bottom)
    return np.clip(np.minimum(dx[None, :], dy[:, None]), 0, None)


def fetch_regional(cfg: S2Config, regional: Frame, out_dir: Path) -> None:
    """Feathered mosaic of the configured same-pass tiles' true colour in the regional frame grid."""
    target = out_dir / "regional_TCI.tif"
    transform, shape = regional.grid()
    if cached_on_grid(target, transform, shape):
        return
    weighted = np.zeros((3, *shape), dtype=float)
    weights = np.zeros(shape, dtype=float)
    for item_id in cfg.regional:
        item = get_item(cfg, item_id, out_dir / "items")
        tile = read_to_grid(item["assets"][TCI_ASSET]["href"], transform, shape, regional.crs, Resampling.average)
        w = edge_distance_weight(item, transform, shape) * (tile > 0).any(axis=0)
        weighted += tile * w
        weights += w
        print(f"  mosaicked {item_id}")
    with np.errstate(invalid="ignore", divide="ignore"):
        mosaic = np.where(weights > 0, weighted / weights, 0)
    write_geotiff(target, np.clip(np.round(mosaic), 0, 255).astype(np.uint8), transform, regional.crs)
    print(f"  wrote {target.name}")


def fetch_sentinel2(cfg: S2Config, frames: dict[str, Frame], out_dir: Path) -> None:
    fetch_local(cfg, frames["local"], out_dir)
    fetch_regional(cfg, frames["regional"], out_dir)
