"""Sentinel-2 L2A burn severity: reflectance, masks, NBR/dNBR, severity classes, perimeter, area.

Steps (all on the 20 m grid of the local frame):
1. reflectance = DN x scale + offset, with scale and offset from the STAC item (DN 0 is no data);
2. NBR = (B8A - B12) / (B8A + B12), NaN where the denominator is not positive;
3. a pixel is masked when either date has an SCL class in the configured list
   (no data, defective, cloud shadow, water, cloud, cirrus), or near-infrared reflectance so low
   that NBR is noise (narrow rivers and deep shadow that SCL misses);
4. dNBR = NBR(pre) - NBR(post);
5. indicative severity classes (Key & Benson 2006, USGS FIREMON);
6. burned = dNBR >= the lowest class bound;
7. the fire perimeter keeps only 8-connected burned patches of at least the minimum size that
   come within the buffer distance of a Sentinel-3 detection of the Omiš fire, so unrelated
   changes elsewhere in the frame (harvests, construction, other burns) are left out.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import shapes
from shapely.geometry import Point, shape
from shapely.ops import unary_union

from .config import S2Config, SeverityClass
from .fetch.earthsearch import BAND_ASSETS, scale_offset

NEIGHBOURS_8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


@dataclass
class BurnResult:
    dnbr: np.ndarray               # NaN where masked
    severity: np.ndarray           # 0 = unburned / masked / outside the perimeter, 1..n = class index + 1
    perimeter_mask: np.ndarray     # burned pixels belonging to the fire
    perimeter: object              # shapely (Multi)Polygon in the frame CRS, simplified
    transform: rasterio.Affine
    area_total_ha: float
    area_by_class_ha: dict[str, float]
    area_ge_027_ha: float
    s3_inside: int
    s3_total: int
    masked_fraction: float


def reflectance(dn: np.ndarray, scale: float, offset: float) -> np.ndarray:
    """Surface reflectance from L2A digital numbers; DN 0 (no data) becomes NaN."""
    values = dn.astype(float) * scale + offset
    values[dn == 0] = np.nan
    return values


def nbr(nir: np.ndarray, swir: np.ndarray) -> np.ndarray:
    """Normalised Burn Ratio, NaN where the denominator is zero or negative."""
    denominator = nir + swir
    with np.errstate(divide="ignore", invalid="ignore"):
        result = (nir - swir) / denominator
    result[~(denominator > 0)] = np.nan
    return result


def invalid_mask(scl: np.ndarray, classes: tuple[int, ...], nir: np.ndarray, dark_nir_max: float) -> np.ndarray:
    """Pixels where NBR cannot be trusted: excluded SCL classes, missing data, or near-zero near-infrared."""
    return np.isin(scl, classes) | ~(nir >= dark_nir_max)


def severity_classes(dnbr: np.ndarray, classes: tuple[SeverityClass, ...]) -> np.ndarray:
    """Class index + 1 for each pixel (0 below the lowest bound or NaN)."""
    bounds = np.array([c.lower for c in classes])
    result = np.zeros(dnbr.shape, dtype=np.uint8)
    valid = np.isfinite(dnbr)
    result[valid] = np.searchsorted(bounds, dnbr[valid], side="right").astype(np.uint8)
    return result


def area_ha(pixel_count: int, pixel_area_ha: float) -> float:
    return float(pixel_count * pixel_area_ha)


def label_components(mask: np.ndarray) -> np.ndarray:
    """Label 8-connected regions of a boolean mask (0 = background, 1..n = region)."""
    labels = np.zeros(mask.shape, dtype=np.int32)
    rows, cols = mask.shape
    current = 0
    for start in zip(*np.nonzero(mask), strict=True):
        if labels[start]:
            continue
        current += 1
        labels[start] = current
        queue = deque([start])
        while queue:
            r, c = queue.popleft()
            for dr, dc in NEIGHBOURS_8:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and mask[nr, nc] and not labels[nr, nc]:
                    labels[nr, nc] = current
                    queue.append((nr, nc))
    return labels


def near_points_mask(shape_rc: tuple[int, int], transform, xs: np.ndarray, ys: np.ndarray,
                     radius_m: float) -> np.ndarray:
    """Pixels whose centre lies within radius_m of any of the points (frame CRS metres)."""
    rows, cols = shape_rc
    col_x = transform.c + (np.arange(cols) + 0.5) * transform.a
    row_y = transform.f + (np.arange(rows) + 0.5) * transform.e
    result = np.zeros(shape_rc, dtype=bool)
    for x, y in zip(xs, ys, strict=True):
        result |= ((col_x[None, :] - x) ** 2 + (row_y[:, None] - y) ** 2) <= radius_m ** 2
    return result


def fire_perimeter_mask(burned: np.ndarray, transform, s3_x: np.ndarray, s3_y: np.ndarray,
                        cfg: S2Config) -> np.ndarray:
    """Burned patches of at least min_patch_ha that come within s3_buffer_km of an Omiš S3 detection."""
    labels = label_components(burned)
    sizes = np.bincount(labels.ravel())
    min_pixels = cfg.min_patch_ha / cfg.pixel_area_ha
    near = near_points_mask(burned.shape, transform, s3_x, s3_y, cfg.s3_buffer_km * 1000)
    touching = np.unique(labels[near & burned])
    keep = [lab for lab in touching if lab > 0 and sizes[lab] >= min_pixels]
    return np.isin(labels, keep)


def polygonise(mask: np.ndarray, transform, simplify_m: float):
    """The mask as a single simplified shapely geometry in the raster's CRS."""
    polygons = [shape(geom) for geom, value in shapes(mask.astype(np.uint8), mask=mask,
                                                      connectivity=8, transform=transform) if value == 1]
    merged = unary_union([p.buffer(0) for p in polygons])
    return merged.simplify(simplify_m, preserve_topology=True)


def load_band(interim_dir: Path, item_id: str, band: str) -> tuple[np.ndarray, rasterio.Affine]:
    with rasterio.open(interim_dir / f"{item_id}_{band}.tif") as src:
        return src.read(1), src.transform


def burn_severity(interim_dir: Path, items: dict[str, dict], cfg: S2Config, s3_x: np.ndarray,
                  s3_y: np.ndarray) -> BurnResult:
    """dNBR, severity, perimeter and areas from the pre- and post-fire items (role 'pre' and 'post')."""
    by_role = {entry.role: entry.id for entry in cfg.local}
    nbrs, invalid, transform = {}, None, None
    for role in ("pre", "post"):
        item_id = by_role[role]
        item = items[item_id]
        nir_dn, transform = load_band(interim_dir, item_id, "B8A")
        swir_dn, _ = load_band(interim_dir, item_id, "B12")
        scl, _ = load_band(interim_dir, item_id, "SCL")
        nir = reflectance(nir_dn, *scale_offset(item, BAND_ASSETS["B8A"]))
        swir = reflectance(swir_dn, *scale_offset(item, BAND_ASSETS["B12"]))
        nbrs[role] = nbr(nir, swir)
        bad = invalid_mask(scl, cfg.mask_scl_classes, nir, cfg.dark_nir_max)
        invalid = bad if invalid is None else invalid | bad

    dnbr = nbrs["pre"] - nbrs["post"]
    dnbr[invalid] = np.nan
    burned = np.isfinite(dnbr) & (dnbr >= cfg.burned_min_dnbr)
    perimeter_mask = fire_perimeter_mask(burned, transform, s3_x, s3_y, cfg)
    severity = severity_classes(dnbr, cfg.severity)
    severity[~perimeter_mask] = 0

    perimeter = polygonise(perimeter_mask, transform, cfg.perimeter_simplify_m)
    by_class = {c.key: area_ha(int((severity == i + 1).sum()), cfg.pixel_area_ha) for i, c in enumerate(cfg.severity)}
    # Moderate-low and above (dNBR >= 0.27): every class except the lowest.
    ge_027 = sum(list(by_class.values())[1:])
    s3_inside = sum(bool(perimeter.contains(Point(x, y))) for x, y in zip(s3_x, s3_y, strict=True))
    return BurnResult(
        dnbr=dnbr, severity=severity, perimeter_mask=perimeter_mask, perimeter=perimeter, transform=transform,
        area_total_ha=area_ha(int(perimeter_mask.sum()), cfg.pixel_area_ha),
        area_by_class_ha=by_class, area_ge_027_ha=ge_027,
        s3_inside=int(s3_inside), s3_total=len(s3_x),
        masked_fraction=float(invalid.mean()),
    )
