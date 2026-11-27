"""Sentinel-3 SLSTR fire radiative power (SL_2_FRP): detections, clustering and coverage.

Quirks of the product (verified on the real files, collection 005):
- FRP_in.nc holds MWIR detections on the 1 km grid (FRP_MWIR, day and night); FRP_an.nc and
  FRP_bn.nc hold SWIR detections on the 500 m grid (FRP_SWIR, night only). They describe
  overlapping detections of the same fires, so FRP is never summed across them. Totals come
  from FRP_in only.
- '-1' in an FRP variable means "not computed"; no _FillValue is declared, so it is converted
  to NaN here.
- 'time' is microseconds since 2000-01-01T00:00Z.
- 'classification' is a CF bitmask (vegetation_fire, offshore_gas_flare, ...).
"""

from __future__ import annotations

import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import netCDF4
import numpy as np

from .config import CoregistrationSpec, S3Config
from .geo import haversine_km

S3_EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)
FRP_FILES = {"in": ("FRP_in.nc", "FRP_MWIR"), "an": ("FRP_an.nc", "FRP_SWIR"), "bn": ("FRP_bn.nc", "FRP_SWIR")}
TOTALS_SOURCE = "in"  # the only file FRP totals are taken from

STATUS_BURNING = "burning"
STATUS_RESIDUAL = "residual"
STATUS_NO_FIRE_CLEAR = "no_fire_clear"
STATUS_NO_FIRE_CLOUDY = "no_fire_cloudy"
STATUS_NOT_COVERED = "not_covered"


@dataclass(frozen=True)
class FirePixel:
    lat: float
    lon: float
    frp_mw: float          # NaN when the product did not compute FRP for this pixel
    time: datetime
    classification: str


@dataclass(frozen=True)
class Coverage:
    """Where the fire sits in this product's 1 km image."""
    nearest_km: float
    overpass: datetime | None = None
    is_day: bool | None = None
    cloud_fraction: float | None = None


@dataclass
class Pass:
    """One Sentinel-3 product, reduced to what matters for the Omiš fire."""
    product_id: str
    coverage: Coverage
    n_in_frame: dict[str, int]
    omis: dict[str, list[FirePixel]] = field(default_factory=dict)          # per file key: the Omiš cluster
    other: dict[str, list[list[FirePixel]]] = field(default_factory=dict)   # per file key: other clusters
    status: str = ""

    @property
    def satellite(self) -> str:
        return f"Sentinel-3{self.product_id[2]}"

    @property
    def sensing_start(self) -> datetime:
        return parse_product_time(self.product_id, 0)

    @property
    def sensing_end(self) -> datetime:
        return parse_product_time(self.product_id, 1)

    @property
    def time(self) -> datetime:
        """Overpass over the fire when covered, otherwise the product's sensing start."""
        return self.coverage.overpass or self.sensing_start

    @property
    def n_px(self) -> dict[str, int]:
        return {key: len(self.omis.get(key, [])) for key in FRP_FILES}

    @property
    def detected(self) -> bool:
        return any(self.omis.get(key) for key in FRP_FILES)

    @property
    def frp_total_mw(self) -> float | None:
        return total_frp(self.omis.get(TOTALS_SOURCE, []))

    @property
    def frp_max_mw(self) -> float | None:
        values = [p.frp_mw for p in self.omis.get(TOTALS_SOURCE, []) if np.isfinite(p.frp_mw)]
        return max(values) if values else None


@dataclass(frozen=True)
class TieFire:
    lat: float          # reference (S3B) position
    lon: float
    north_km: float     # target position minus reference position
    east_km: float


@dataclass(frozen=True)
class Coregistration:
    """A measured position offset of one pass relative to a reference pass, and the fires it rests on."""
    target: str
    reference: str
    north_km: float     # mean offset of the target; the correction moves pixels by minus this
    east_km: float
    ties: tuple[TieFire, ...]

    @property
    def distance_km(self) -> float:
        return float(np.hypot(self.north_km, self.east_km))


@dataclass
class S3Result:
    passes: list[Pass]
    ref_lat: float
    ref_lon: float
    coregistrations: tuple[Coregistration, ...] = ()

    def omis_pixels(self, statuses: tuple[str, ...] = (STATUS_BURNING, STATUS_RESIDUAL)) -> list[FirePixel]:
        """All FRP_in pixels of the Omiš cluster in passes with the given statuses."""
        return [p for ps in self.passes if ps.status in statuses for p in ps.omis.get(TOTALS_SOURCE, [])]


# ----------------------------------------------------------------------------- reading

def parse_product_time(product_id: str, index: int) -> datetime:
    """Sensing start (index 0) or end (index 1) from a Sentinel-3 product name."""
    stamp = product_id[16:31] if index == 0 else product_id[32:47]
    return datetime.strptime(stamp, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)


def s3_time(microseconds: int) -> datetime:
    """Convert the FRP 'time' value (microseconds since 2000-01-01T00:00Z) to a UTC datetime."""
    return S3_EPOCH + timedelta(microseconds=int(microseconds))


def frp_values(raw: np.ndarray) -> np.ndarray:
    """FRP in MW as floats, with the '-1 = not computed' marker turned into NaN."""
    values = np.ma.filled(np.ma.asarray(raw, dtype=float), np.nan)
    values[values < 0] = np.nan
    return values


def decode_flag_attrs(var) -> dict[str, tuple[int, int]]:
    """CF flag attributes -> {meaning: (mask, value)}. A flag is set where (data & mask) == value."""
    names = var.getncattr("flag_meanings").split()
    masks = np.atleast_1d(var.getncattr("flag_masks")).astype(np.int64)
    values = (np.atleast_1d(var.getncattr("flag_values")).astype(np.int64)
              if "flag_values" in var.ncattrs() else masks)
    return {n: (int(m), int(v)) for n, m, v in zip(names, masks, values, strict=True)}


def flag_is_set(data, flags: dict[str, tuple[int, int]], name: str) -> np.ndarray:
    mask, value = flags[name]
    return (np.asarray(data).astype(np.int64) & mask) == value


def class_name(code: int, flags: dict[str, tuple[int, int]]) -> str:
    names = [n for n, (m, v) in flags.items() if n != "spare" and (code & m) == v]
    return "+".join(names) if names else f"code {code}"


def product_path(raw_dir: Path, product_id: str) -> Path:
    """Locate a product as an unzipped .SEN3 folder or a zip."""
    for suffix in (".SEN3", ".SEN3.zip", ".zip"):
        candidate = raw_dir / f"{product_id}{suffix}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Sentinel-3 product not found in {raw_dir}: {product_id}")


@contextmanager
def open_member(path: Path, basename: str) -> Iterator[netCDF4.Dataset]:
    """Open one netCDF file of a product, from a .SEN3 folder or straight from inside the zip."""
    if path.is_dir():
        ds = netCDF4.Dataset(path / basename)
    else:
        with zipfile.ZipFile(path) as zf:
            member = next((m for m in zf.namelist() if m.rsplit("/", 1)[-1] == basename), None)
            if member is None:
                raise FileNotFoundError(f"{basename} not in {path.name}")
            ds = netCDF4.Dataset(basename, memory=zf.read(member))
    try:
        yield ds
    finally:
        ds.close()


def read_detections(ds: netCDF4.Dataset, frp_var: str) -> list[FirePixel]:
    """All fire detections in one FRP_*.nc file."""
    lat = np.ma.filled(np.ma.asarray(ds["latitude"][:], dtype=float), np.nan)
    lon = np.ma.filled(np.ma.asarray(ds["longitude"][:], dtype=float), np.nan)
    frp = frp_values(ds[frp_var][:])
    times = np.asarray(ds["time"][:], dtype=np.int64)
    classes = np.asarray(ds["classification"][:], dtype=np.int64)
    flags = decode_flag_attrs(ds["classification"])
    return [
        FirePixel(float(lat[k]), float(lon[k]), float(frp[k]), s3_time(times[k]), class_name(int(classes[k]), flags))
        for k in range(lat.size)
        if np.isfinite(lat[k]) and np.isfinite(lon[k])
    ]


def check_coverage(path: Path, lat: float, lon: float, cfg: S3Config) -> Coverage:
    """Is the point inside this product's 1 km image; if so, when was it seen and how cloudy was it?"""
    with open_member(path, "geodetic_in.nc") as geo:
        grid_lat = np.ma.filled(np.ma.asarray(geo["latitude_in"][:], dtype=float), np.nan)
        grid_lon = np.ma.filled(np.ma.asarray(geo["longitude_in"][:], dtype=float), np.nan)
    dist = haversine_km(lat, lon, grid_lat, grid_lon)
    if not np.isfinite(dist).any():
        return Coverage(float("inf"))
    row, col = np.unravel_index(np.nanargmin(dist), dist.shape)
    nearest = float(dist[row, col])
    if nearest > cfg.coverage_max_km:
        return Coverage(nearest)

    # The 2-D 'flags' image in FRP_in.nc is on the same 1 km grid as geodetic_in.nc.
    with open_member(path, "FRP_in.nc") as ds:
        flag_meanings = decode_flag_attrs(ds["flags"])
        flags = np.asarray(ds["flags"][:])
    is_day = cloud = None
    if flags.shape == dist.shape:
        is_day = bool(flag_is_set(flags[row, col], flag_meanings, "day"))
        cloud = float(flag_is_set(flags[dist <= cfg.cloud_window_km], flag_meanings, "frp_cloud").mean())

    # Row time stamps are more reliable than the per-pixel 'time', which jitters by about 30 s.
    overpass = None
    with open_member(path, "time_in.nc") as tds:
        stamps = tds["time_stamp_i"][:]
        if stamps.shape[0] == dist.shape[0] and not np.ma.is_masked(stamps[row]):
            overpass = s3_time(int(stamps[row]))
    return Coverage(nearest, overpass, is_day, cloud)


# ----------------------------------------------------------------------------- analysis

def total_frp(pixels: list[FirePixel]) -> float | None:
    """Sum of FRP over pixels from ONE file. Callers must never mix in/an/bn pixels here."""
    values = [p.frp_mw for p in pixels if np.isfinite(p.frp_mw)]
    return float(sum(values)) if values else None


def cluster_labels(lat: np.ndarray, lon: np.ndarray, link_km: float) -> np.ndarray:
    """Single-linkage clustering: pixels closer than link_km (directly or through a chain) share a label."""
    n = len(lat)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    dist = haversine_km(np.asarray(lat)[:, None], np.asarray(lon)[:, None],
                        np.asarray(lat)[None, :], np.asarray(lon)[None, :])
    for i, j in zip(*np.nonzero(np.triu(dist <= link_km, k=1)), strict=True):
        parent[find(int(i))] = find(int(j))
    return np.array([find(i) for i in range(n)], dtype=int)


def split_clusters(pixels: list[FirePixel], ref_lat: float, ref_lon: float,
                   link_km: float) -> tuple[list[FirePixel], list[list[FirePixel]]]:
    """Cluster the pixels; the cluster whose centroid is nearest the reference point is the Omiš fire."""
    if not pixels:
        return [], []
    labels = cluster_labels(np.array([p.lat for p in pixels]), np.array([p.lon for p in pixels]), link_km)
    clusters = [[p for p, lab in zip(pixels, labels, strict=True) if lab == u] for u in np.unique(labels)]

    def centroid_distance(cluster: list[FirePixel]) -> float:
        return float(haversine_km(ref_lat, ref_lon, np.mean([p.lat for p in cluster]),
                                  np.mean([p.lon for p in cluster])))

    clusters.sort(key=centroid_distance)
    return clusters[0], clusters[1:]


def classify(p: Pass, peak_total_mw: float, cfg: S3Config) -> str:
    """burning / residual (detected, but a small share of the peak) / no fire (clear or cloudy) / not covered."""
    if p.detected:
        total = p.frp_total_mw or 0.0
        return STATUS_RESIDUAL if total < cfg.residual_fraction_of_peak * peak_total_mw else STATUS_BURNING
    if p.coverage.nearest_km > cfg.coverage_max_km:
        return STATUS_NOT_COVERED
    if p.coverage.cloud_fraction is not None and p.coverage.cloud_fraction > cfg.cloudy_fraction:
        return STATUS_NO_FIRE_CLOUDY
    return STATUS_NO_FIRE_CLEAR


def frp_weighted_centroid(pixels: list[FirePixel]) -> tuple[float, float]:
    """FRP-weighted mean position (lat, lon) of pixels with a valid FRP."""
    valid = [p for p in pixels if np.isfinite(p.frp_mw) and p.frp_mw > 0]
    if not valid:
        raise ValueError("no pixels with valid FRP to compute a centroid")
    w = np.array([p.frp_mw for p in valid])
    return (float(np.average([p.lat for p in valid], weights=w)),
            float(np.average([p.lon for p in valid], weights=w)))


def cluster_centres(pixels: list[FirePixel], link_km: float, min_total_mw: float) -> list[tuple[float, float]]:
    """FRP-weighted centres (lat, lon) of the fire clusters whose total FRP is at least min_total_mw."""
    valid = [p for p in pixels if np.isfinite(p.frp_mw) and p.frp_mw > 0]
    if not valid:
        return []
    labels = cluster_labels(np.array([p.lat for p in valid]), np.array([p.lon for p in valid]), link_km)
    centres = []
    for u in np.unique(labels):
        group = [p for p, lab in zip(valid, labels, strict=True) if lab == u]
        if sum(p.frp_mw for p in group) >= min_total_mw:
            centres.append(frp_weighted_centroid(group))
    return centres


def offset_km(lat: float, lon: float, ref_lat: float, ref_lon: float) -> tuple[float, float]:
    """(north, east) in km from the reference position to the position (small distances)."""
    north = (lat - ref_lat) * 111.2
    east = (lon - ref_lon) * 111.2 * np.cos(np.radians(ref_lat))
    return float(north), float(east)


def measure_offset(target: list[FirePixel], reference: list[FirePixel], spec: CoregistrationSpec,
                   link_km: float, exclude: tuple[float, float, float]) -> Coregistration:
    """Mean position offset of the target pass from the reference pass, over fires seen by both.

    `exclude` is (lat, lon, radius_km): fires within it (the fire under study) are not used as ties,
    so the correction does not depend on the observation it corrects.
    """
    ex_lat, ex_lon, ex_radius = exclude
    ref_centres = cluster_centres(reference, link_km, spec.min_cluster_mw)
    ties = []
    for lat, lon in cluster_centres(target, link_km, spec.min_cluster_mw):
        if not ref_centres or float(haversine_km(lat, lon, ex_lat, ex_lon)) <= ex_radius:
            continue
        ref_lat, ref_lon = min(ref_centres, key=lambda c: float(haversine_km(lat, lon, c[0], c[1])))
        if float(haversine_km(lat, lon, ref_lat, ref_lon)) <= spec.match_km:
            ties.append(TieFire(ref_lat, ref_lon, *offset_km(lat, lon, ref_lat, ref_lon)))
    if len(ties) < spec.min_ties:
        raise ValueError(f"only {len(ties)} tie fires for {spec.target[:24]}, need {spec.min_ties}")
    return Coregistration(spec.target, spec.reference, float(np.mean([t.north_km for t in ties])),
                          float(np.mean([t.east_km for t in ties])), tuple(ties))


def shift_pixels(pixels: list[FirePixel], north_km: float, east_km: float) -> list[FirePixel]:
    """Move pixels by (north_km, east_km)."""
    return [replace(p, lat=p.lat + north_km / 111.2,
                    lon=p.lon + east_km / (111.2 * np.cos(np.radians(p.lat)))) for p in pixels]


def _assign(raw: list[tuple[Pass, dict[str, list[FirePixel]]]], lat: float, lon: float,
            cfg: S3Config) -> list[Pass]:
    """Cluster each pass's candidate pixels around (lat, lon) and set the statuses."""
    passes = []
    for base, candidates in raw:
        p = replace(base, omis={}, other={})
        for key, pixels in candidates.items():
            near = [px for px in pixels
                    if float(haversine_km(lat, lon, px.lat, px.lon)) <= cfg.search_radius_km]
            p.omis[key], p.other[key] = split_clusters(near, lat, lon, cfg.cluster_link_km)
        passes.append(p)
    peak = max((p.frp_total_mw or 0.0) for p in passes)
    for p in passes:
        p.status = classify(p, peak, cfg)
    return passes


def process_sentinel3(raw_dir: Path, cfg: S3Config, search_lat: float, search_lon: float) -> S3Result:
    """Read every configured product and work out the Omiš fire in each pass.

    Passes listed under coregistration are first moved onto their reference pass (see
    measure_offset). The reference point is the FRP-weighted centroid of all Omiš-cluster FRP_in
    pixels in the burning passes. It is found in two rounds: cluster around the configured search
    point, compute the centroid, then cluster again around the centroid (and check it no longer moves).
    """
    raw: list[tuple[Pass, dict[str, list[FirePixel]]]] = []
    paths = {}
    for product_id in cfg.products:
        path = product_path(raw_dir, product_id)
        paths[product_id] = path
        candidates, n_frame = {}, {}
        for key, (filename, frp_var) in FRP_FILES.items():
            with open_member(path, filename) as ds:
                candidates[key] = read_detections(ds, frp_var)
            n_frame[key] = len(candidates[key])
        raw.append((Pass(product_id, Coverage(float("nan")), n_frame), candidates))

    coregistrations = []
    for spec in cfg.coregistration:
        target_in = []
        for frame in spec.tie_frames:
            with open_member(product_path(raw_dir, frame), FRP_FILES[TOTALS_SOURCE][0]) as ds:
                target_in += read_detections(ds, FRP_FILES[TOTALS_SOURCE][1])
        reference_in = next(c for p, c in raw if p.product_id == spec.reference)[TOTALS_SOURCE]
        co = measure_offset(target_in, reference_in, spec, cfg.cluster_link_km,
                            (search_lat, search_lon, cfg.search_radius_km))
        coregistrations.append(co)
        raw = [(p, {k: shift_pixels(v, -co.north_km, -co.east_km) for k, v in c.items()})
               if p.product_id == spec.target else (p, c) for p, c in raw]

    # Coverage is needed for the status of passes without detections; use the search point first.
    raw = [(replace(p, coverage=check_coverage(paths[p.product_id], search_lat, search_lon, cfg)), c)
           for p, c in raw]
    passes = _assign(raw, search_lat, search_lon, cfg)
    ref_lat, ref_lon = frp_weighted_centroid(
        [px for p in passes if p.status == STATUS_BURNING for px in p.omis[TOTALS_SOURCE]])

    raw = [(replace(p, coverage=check_coverage(paths[p.product_id], ref_lat, ref_lon, cfg)), c) for p, c in raw]
    passes = _assign(raw, ref_lat, ref_lon, cfg)
    check_lat, check_lon = frp_weighted_centroid(
        [px for p in passes if p.status == STATUS_BURNING for px in p.omis[TOTALS_SOURCE]])
    if float(haversine_km(ref_lat, ref_lon, check_lat, check_lon)) > 0.01:
        raise RuntimeError("the reference point did not settle after re-clustering")

    passes.sort(key=lambda p: (p.time, p.product_id))
    return S3Result(passes, ref_lat, ref_lon, tuple(coregistrations))


# ----------------------------------------------------------------------------- density surface

def gaussian_blur(grid: np.ndarray, sigma_px: float) -> np.ndarray:
    """Separable Gaussian blur that keeps the grid's total (the kernel sums to 1; edges are zero-padded)."""
    if sigma_px <= 0:
        return grid.copy()
    radius = int(3 * sigma_px) + 1
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (x / sigma_px) ** 2)
    kernel /= kernel.sum()
    rows = np.apply_along_axis(lambda r: np.convolve(r, kernel, mode="same"), 1, grid)
    return np.apply_along_axis(lambda c: np.convolve(c, kernel, mode="same"), 0, rows)


def frp_density(xs: np.ndarray, ys: np.ndarray, frp_mw: np.ndarray, shape: tuple[int, int], res_m: float,
                footprint_km: float, soften_m: float) -> np.ndarray:
    """Fire radiative power per km2 on a grid, from detections at grid coordinates (xs, ys) in grid pixels.

    Each detection's FRP is spread evenly over its square footprint (so a lone 1 km pixel of 300 MW
    gives 300 MW/km2), then softened with a Gaussian. Summing density x cell area gives back the total FRP.
    """
    grid = np.zeros(shape, dtype=float)
    half = footprint_km * 1000 / res_m / 2
    cell_km2 = (res_m / 1000) ** 2
    for x, y, mw in zip(xs, ys, frp_mw, strict=True):
        if not np.isfinite(mw):
            continue
        x0, x1 = round(x - half), round(x + half)
        y0, y1 = round(y - half), round(y + half)
        # MW per km2 over the footprint; any part of a footprint off the grid is simply not drawn.
        grid[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] += mw / ((x1 - x0) * (y1 - y0) * cell_km2)
    return gaussian_blur(grid, soften_m / res_m)
