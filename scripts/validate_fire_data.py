"""Feasibility check for the Omiš wildfire (13-14 Aug 2026) multi-satellite idea.

This is the feasibility check that ran before the project was built; the pipeline in src/omisfire
replaces it. It is kept as a record of how the data was first validated.

Answers two questions:
  1. Sentinel-3 SLSTR FRP: is the Omiš fire detected in the passes we downloaded, and if a pass has
     no detection, is that because the fire was out, because it was cloudy, or because Omiš is not
     inside that frame at all?
  2. Sentinel-5P CO: is the CO column over Omiš on 14 Aug clearly above the regional background,
     while the 13 Aug baseline (before the fire started) is not?

Usage:
    pip install numpy netCDF4 matplotlib
    python scripts/validate_fire_data.py --data-dir data/raw --plots
    python scripts/validate_fire_data.py --data-dir data/raw --verbose     # also list every fire pixel

The script searches --data-dir recursively for:
  - Sentinel-3 FRP products: *SL_2_FRP* as .zip files or unzipped *.SEN3 folders
  - Sentinel-5P CO products: S5P_*L2__CO_*.nc

Sentinel-3 SL_2_FRP product layout (verified on the real products, collection 005):
  FRP_in.nc   MWIR detections on the 1 km grid      -> FRP_MWIR    (day and night)
  FRP_an.nc   SWIR detections, 500 m grid, stripe A -> FRP_SWIR    (night only)
  FRP_bn.nc   SWIR detections, 500 m grid, stripe B -> FRP_SWIR    (night only)
  Each FRP_*.nc holds 1-D arrays along a 'fires' dimension (latitude, longitude, time, classification ...)
  plus a 2-D 'flags' image (rows x columns) with cloud / day / night / fire test bits.
  geodetic_in.nc holds the 1 km image grid latitude_in / longitude_in, used here for the coverage check.
  The three files describe overlapping detections of the same fires, so their FRP must not be summed.
"""

from __future__ import annotations

import argparse
import re
import sys
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

try:
    import netCDF4
except ImportError:  # pragma: no cover - only hit on a machine without the library
    sys.exit("netCDF4 is missing. Install it with:  pip install netCDF4")

# Approximate centre of the Omiš fire area (WGS84). The fire started near Lokva Rogoznica,
# a few km east of Omiš; the radii below are wide enough to cover both.
FIRE_LAT = 43.44
FIRE_LON = 16.72
FIRE_START_UTC = datetime(2026, 8, 13, 18, 15, tzinfo=timezone.utc)  # first report, 20:15 CEST
CEST = timezone(timedelta(hours=2), "CEST")

S3_RADIUS_KM = 15.0          # fire pixels closer than this are candidates for "the Omiš fire"
S3_CLUSTER_LINK_KM = 3.0     # pixels closer than this to each other belong to the same fire cluster
S3_COVERAGE_MAX_KM = 2.0     # if no 1 km image pixel is this close to the centre, Omiš is outside the frame
S3_CLOUD_WINDOW_KM = 10.0    # cloud fraction is measured within this radius of the centre
S3_CLOUDY_FRACTION = 0.5     # above this, a non-detection is attributed to cloud
S3_CONTEXT_KM = 300.0        # for plots: other fires in the region
S3_EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)  # FRP 'time' is microseconds since this epoch
S3_FILES = {                 # file -> (description, FRP variable that belongs to that detection type)
    "FRP_in.nc": ("MWIR 1 km", "FRP_MWIR"),
    "FRP_an.nc": ("SWIR 500 m A", "FRP_SWIR"),
    "FRP_bn.nc": ("SWIR 500 m B", "FRP_SWIR"),
}

S5P_LOCAL_KM = 30.0          # "over the fire"
S5P_NEAR_KM = 100.0          # plume may drift downwind
S5P_BG_INNER_KM = 150.0      # regional background ring
S5P_BG_OUTER_KM = 400.0
S5P_QA_MIN = 0.5             # recommended quality threshold for the CO product (keeps qa 0.7 and 1.0)
S5P_SIGNAL_SIGMA = 2.0       # enhancement (in robust background sigma) that counts as a clear signal
# Prefer the stripe-corrected column when the product has it (processor 2.4+), else the plain column.
S5P_CO_VARIABLES = ("carbonmonoxide_total_column_corrected", "carbonmonoxide_total_column")
MOL_M2_TO_1E18_MOLEC_CM2 = 6.02214076e23 / 1e4 / 1e18  # mol/m2 -> 1e18 molecules/cm2

EARTH_RADIUS_KM = 6371.0

# ----------------------------------------------------------------------------- helpers

def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km; works element-wise on numpy arrays."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

def bearing_deg(lat1, lon1, lat2, lon2):
    """Initial bearing from point 1 to point 2 in degrees (0 = north, 90 = east)."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    x = np.sin(lon2 - lon1) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(lon2 - lon1)
    return (np.degrees(np.arctan2(x, y)) + 360.0) % 360.0

def to_float_array(var) -> np.ndarray:
    """Read a netCDF variable (scaling + fill values applied by netCDF4) into a float array with NaN for missing."""
    data = var[:]
    if np.ma.isMaskedArray(data):
        return np.ma.filled(data.astype(float), np.nan)
    return np.asarray(data, dtype=float)

def describe_variables(ds) -> str:
    return "\n".join(f"      {name:35s} dims={var.dimensions} shape={var.shape}" for name, var in ds.variables.items())

def require_vars(ds, filename: str, *names: str) -> None:
    missing = [n for n in names if n not in ds.variables]
    if missing:
        raise KeyError(f"{filename}: missing variable(s) {missing}. Variables are:\n{describe_variables(ds)}")

def decode_flag_attrs(var) -> dict[str, tuple[int, int]]:
    """CF flag attributes -> {meaning: (mask, value)}. A flag is set where (data & mask) == value."""
    names = var.getncattr("flag_meanings").split()
    masks = np.atleast_1d(var.getncattr("flag_masks")).astype(np.int64)
    values = (np.atleast_1d(var.getncattr("flag_values")).astype(np.int64)
              if "flag_values" in var.ncattrs() else masks)
    return {n: (int(m), int(v)) for n, m, v in zip(names, masks, values)}

def flag_is_set(data: np.ndarray, flags: dict[str, tuple[int, int]], name: str) -> np.ndarray:
    mask, value = flags[name]
    return (np.asarray(data).astype(np.int64) & mask) == value

def region_stats(values: np.ndarray) -> dict:
    """Summary statistics; 'sigma' is the robust standard deviation 1.4826 * MAD (insensitive to plumes / outliers)."""
    v = values[np.isfinite(values)]
    if v.size == 0:
        return {"n": 0, "median": np.nan, "p90": np.nan, "max": np.nan, "sigma": np.nan}
    median = float(np.median(v))
    return {
        "n": int(v.size),
        "median": median,
        "p90": float(np.percentile(v, 90)),
        "max": float(np.max(v)),
        "sigma": float(1.4826 * np.median(np.abs(v - median))),
    }

def product_date(name: str) -> str:
    m = re.search(r"(\d{8})T(\d{6})", name)
    return f"{m.group(1)}T{m.group(2)}" if m else name

def product_start(name: str) -> datetime | None:
    m = re.search(r"(\d{8}T\d{6})", name)
    return datetime.strptime(m.group(1), "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc) if m else None

def fmt_time(dt: datetime | None) -> str:
    if dt is None:
        return "n/a"
    return f"{dt:%d %b %H:%M} UTC ({dt.astimezone(CEST):%H:%M} CEST)"

# ----------------------------------------------------------------------------- Sentinel-3 FRP

@dataclass
class FirePixel:
    lat: float
    lon: float
    dist_km: float
    frp_mw: float            # NaN when the product has no FRP for this pixel (stored as -1)
    time: datetime
    classification: str

@dataclass
class Cluster:
    pixels: list[FirePixel]

    @property
    def lat(self) -> float:
        return float(np.mean([p.lat for p in self.pixels]))

    @property
    def lon(self) -> float:
        return float(np.mean([p.lon for p in self.pixels]))

    @property
    def total_frp(self) -> float:
        return float(np.nansum([p.frp_mw for p in self.pixels]))

    @property
    def max_frp(self) -> float:
        vals = [p.frp_mw for p in self.pixels if np.isfinite(p.frp_mw)]
        return max(vals) if vals else np.nan

    def describe(self) -> str:
        d = float(haversine_km(FIRE_LAT, FIRE_LON, self.lat, self.lon))
        b = float(bearing_deg(FIRE_LAT, FIRE_LON, self.lat, self.lon))
        return (f"{len(self.pixels):3d} px, total FRP {self.total_frp:8.1f} MW, max {self.max_frp:7.1f} MW, "
                f"centroid {self.lat:.3f}N {self.lon:.3f}E ({d:.1f} km, bearing {b:.0f} deg)")

@dataclass
class FileResult:
    file: str
    description: str
    frp_var: str
    total_in_frame: int
    fire_cluster: Cluster | None                 # the cluster nearest the fire centre = the Omiš fire
    other_clusters: list[Cluster]                # other hotspots inside S3_RADIUS_KM (separate fires)
    context: list[tuple[float, float, float]]    # (lat, lon, frp) of all detections within S3_CONTEXT_KM

@dataclass
class Coverage:
    nearest_km: float
    overpass: datetime | None = None
    is_day: bool | None = None
    cloud_fraction: float | None = None

    @property
    def covered(self) -> bool:
        return self.nearest_km <= S3_COVERAGE_MAX_KM

@dataclass
class S3ProductResult:
    name: str
    coverage: Coverage
    files: list[FileResult] = field(default_factory=list)

    @property
    def satellite(self) -> str:
        return self.name[:3]

    @property
    def start(self) -> datetime | None:
        return product_start(self.name)

    @property
    def when(self) -> datetime | None:
        """Overpass time over the fire if the frame covers it, else the product sensing start."""
        return self.coverage.overpass or self.start

    @property
    def detected(self) -> bool:
        return any(f.fire_cluster is not None for f in self.files)

    @property
    def status(self) -> str:
        if self.detected:
            return "DETECTED"
        if not self.coverage.covered:
            return "NOT COVERED"
        if self.coverage.cloud_fraction is not None and self.coverage.cloud_fraction > S3_CLOUDY_FRACTION:
            return "NO DETECTION (cloudy)"
        return "NO DETECTION (clear sky)"

    def file(self, name: str) -> FileResult | None:
        return next((f for f in self.files if f.file == name), None)

def iter_s3_products(data_dir: Path):
    """Yield (product_name, path) for zipped or unzipped Sentinel-3 FRP products."""
    seen = set()
    for path in sorted(data_dir.rglob("*SL_2_FRP*")):
        if path.is_dir() and path.name.endswith(".SEN3"):
            key = path.name.removesuffix(".SEN3")
        elif path.is_file() and path.suffix.lower() == ".zip":
            key = path.name.removesuffix(".zip").removesuffix(".SEN3")
        else:
            continue
        if key not in seen:
            seen.add(key)
            yield key, path

@contextmanager
def open_product_file(product_path: Path, basename: str):
    """Open one netCDF file of a product, from an unzipped .SEN3 folder or directly from inside the zip."""
    if product_path.is_dir():
        matches = sorted(product_path.rglob(basename))
        if not matches:
            raise FileNotFoundError(f"{basename} not found in {product_path.name}")
        ds = netCDF4.Dataset(matches[0])
    else:
        with zipfile.ZipFile(product_path) as zf:
            member = next((m for m in zf.namelist() if m.rsplit("/", 1)[-1] == basename), None)
            if member is None:
                raise FileNotFoundError(f"{basename} not found in {product_path.name}")
            ds = netCDF4.Dataset(basename, memory=zf.read(member))
    try:
        yield ds
    finally:
        ds.close()

def cluster_labels(lat: np.ndarray, lon: np.ndarray, link_km: float) -> np.ndarray:
    """Single-linkage clustering: pixels closer than link_km (directly or through a chain) share a label."""
    n = len(lat)
    parent = np.arange(n)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    dist = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    for i, j in zip(*np.nonzero(np.triu(dist <= link_km, k=1))):
        parent[find(i)] = find(j)
    return np.array([find(i) for i in range(n)])

def analyse_frp_file(ds, filename: str) -> FileResult:
    description, frp_name = S3_FILES[filename]
    require_vars(ds, filename, "latitude", "longitude", "time", "classification", frp_name)
    lat = to_float_array(ds["latitude"])
    lon = to_float_array(ds["longitude"])
    frp = to_float_array(ds[frp_name])
    frp[frp < 0] = np.nan                         # -1 marks "no FRP computed" (no _FillValue is declared)
    times = np.asarray(ds["time"][:], dtype=np.int64)
    classes = np.asarray(ds["classification"][:], dtype=np.int64)
    class_flags = decode_flag_attrs(ds["classification"])

    valid = np.isfinite(lat) & np.isfinite(lon)
    lat, lon, frp, times, classes = lat[valid], lon[valid], frp[valid], times[valid], classes[valid]
    dist = haversine_km(FIRE_LAT, FIRE_LON, lat, lon)

    def class_name(code: int) -> str:
        names = [n for n, (m, v) in class_flags.items() if n != "spare" and (code & m) == v]
        return "+".join(names) if names else f"code {code}"

    near = np.flatnonzero(dist <= S3_RADIUS_KM)
    pixels = [FirePixel(float(lat[k]), float(lon[k]), float(dist[k]), float(frp[k]),
                        S3_EPOCH + timedelta(microseconds=int(times[k])), class_name(int(classes[k])))
              for k in near]

    fire_cluster, others = None, []
    if pixels:
        labels = cluster_labels(lat[near], lon[near], S3_CLUSTER_LINK_KM)
        clusters = [Cluster([p for p, lab in zip(pixels, labels) if lab == u]) for u in np.unique(labels)]
        clusters.sort(key=lambda c: min(p.dist_km for p in c.pixels))
        fire_cluster, others = clusters[0], clusters[1:]

    in_context = dist <= S3_CONTEXT_KM
    context = list(zip(lat[in_context].tolist(), lon[in_context].tolist(), frp[in_context].tolist()))
    return FileResult(filename, description, frp_name, int(valid.sum()), fire_cluster, others, context)

def check_coverage(product_path: Path) -> Coverage:
    """Is the fire centre inside this frame, is it day or night there, and how cloudy is it around the fire?"""
    with open_product_file(product_path, "geodetic_in.nc") as geo:
        require_vars(geo, "geodetic_in.nc", "latitude_in", "longitude_in")
        dist = haversine_km(FIRE_LAT, FIRE_LON, to_float_array(geo["latitude_in"]), to_float_array(geo["longitude_in"]))
    if not np.isfinite(dist).any():
        return Coverage(np.inf)
    nearest = np.unravel_index(np.nanargmin(dist), dist.shape)
    coverage = Coverage(float(dist[nearest]))
    if not coverage.covered:
        return coverage

    # The 2-D 'flags' image in FRP_in.nc is on the same 1 km grid as geodetic_in.nc.
    with open_product_file(product_path, "FRP_in.nc") as ds:
        flags_var = ds["flags"]
        if flags_var.shape != dist.shape:
            return coverage
        meanings = decode_flag_attrs(flags_var)
        flags = np.asarray(flags_var[:])
    coverage.is_day = bool(flag_is_set(flags[nearest], meanings, "day"))
    window = dist <= S3_CLOUD_WINDOW_KM
    coverage.cloud_fraction = float(flag_is_set(flags[window], meanings, "frp_cloud").mean())

    # Row time stamps are more reliable than the per-pixel 'time' in FRP_*.nc (which jitters by ~30 s).
    with open_product_file(product_path, "time_in.nc") as tds:
        if "time_stamp_i" in tds.variables and tds["time_stamp_i"].shape[0] == dist.shape[0]:
            stamp = tds["time_stamp_i"][nearest[0]]
            if not np.ma.is_masked(stamp):
                coverage.overpass = S3_EPOCH + timedelta(microseconds=int(stamp))
    return coverage

def print_s3_product(r: S3ProductResult, verbose: bool) -> None:
    c = r.coverage
    print(f"\n  {r.name}")
    print(f"    sensing start {fmt_time(r.start)}")
    if not c.covered:
        print(f"    coverage: Omiš is OUTSIDE this frame (nearest 1 km pixel is {c.nearest_km:.1f} km away)")
    else:
        daynight = "n/a" if c.is_day is None else ("day" if c.is_day else "night")
        cloud = "n/a" if c.cloud_fraction is None else f"{c.cloud_fraction:.0%}"
        print(f"    coverage: inside frame (nearest pixel {c.nearest_km:.2f} km), overpass {fmt_time(c.overpass)}, "
              f"{daynight}, cloud within {S3_CLOUD_WINDOW_KM:.0f} km: {cloud}")
    for f in r.files:
        n_near = (len(f.fire_cluster.pixels) if f.fire_cluster else 0) + sum(len(o.pixels) for o in f.other_clusters)
        print(f"    {f.file:10s} {f.description:13s} fires in frame: {f.total_in_frame:4d} | "
              f"within {S3_RADIUS_KM:.0f} km: {n_near:3d}")
        if f.fire_cluster:
            print(f"      Omiš fire     {f.fire_cluster.describe()}  [{f.frp_var}]")
        for o in f.other_clusters:
            print(f"      other hotspot {o.describe()}  -> separate fire, not counted")
        if verbose:
            for p in sorted((f.fire_cluster.pixels if f.fire_cluster else []), key=lambda p: p.dist_km):
                frp = f"{p.frp_mw:7.1f} MW" if np.isfinite(p.frp_mw) else "    n/a   "
                print(f"        {p.lat:.4f}N {p.lon:.4f}E  {p.dist_km:4.1f} km  {frp}  "
                      f"{p.time:%H:%M:%S} UTC  {p.classification}")
    print(f"    => {r.status}")

def check_sentinel3(data_dir: Path, verbose: bool) -> list[S3ProductResult]:
    print("=" * 78)
    print("SENTINEL-3 SLSTR FRP - is the Omiš fire detected?")
    print(f"  fire centre {FIRE_LAT:.3f}N {FIRE_LON:.3f}E, search radius {S3_RADIUS_KM:.0f} km, "
          f"pixels within {S3_CLUSTER_LINK_KM:.0f} km of each other form one fire")
    print("=" * 78)
    products = list(iter_s3_products(data_dir))
    if not products:
        print(f"  No *SL_2_FRP* products found under {data_dir.resolve()}")
        return []

    results = []
    for name, path in products:
        try:
            result = S3ProductResult(name, check_coverage(path))
            for filename in S3_FILES:
                with open_product_file(path, filename) as ds:
                    result.files.append(analyse_frp_file(ds, filename))
        except (FileNotFoundError, KeyError, OSError, zipfile.BadZipFile) as exc:
            print(f"\n  {name}\n    !! could not read: {exc}")
            continue
        print_s3_product(result, verbose)
        results.append(result)

    results.sort(key=lambda r: r.when or datetime.max.replace(tzinfo=timezone.utc))
    print(f"\n  TIMELINE (fire first reported {fmt_time(FIRE_START_UTC)}; FRP from FRP_in, MWIR 1 km)")
    print(f"    {'sat':3s}  {'over Omiš (or frame start)':30s}  {'status':25s}  {'px in/an/bn':>11s}  {'total FRP':>10s}")
    for r in results:
        counts = "/".join(str(len(f.fire_cluster.pixels)) if f.fire_cluster else "0" for f in r.files)
        fin = r.file("FRP_in.nc")
        total = f"{fin.fire_cluster.total_frp:7.1f} MW" if fin and fin.fire_cluster else "-"
        print(f"    {r.satellite:3s}  {fmt_time(r.when):30s}  {r.status:25s}  {counts:>11s}  {total:>10s}")

    detected = [r for r in results if r.detected]
    print("\n  RESULT:", f"PASS - Omiš fire detected in {len(detected)} of {len(results)} products" if detected
          else "NO DETECTION near Omiš in these products")
    return results

# ----------------------------------------------------------------------------- Sentinel-5P CO

@dataclass
class S5PResult:
    name: str
    co_variable: str
    overpass: datetime | None
    nearest_km: float
    nearest_ground_pixel: int
    nadir_ground_pixel: int
    nearest_qa: float
    local: dict
    near: dict
    background: dict
    near_max_lat: float
    near_max_lon: float
    near_max_dist: float
    near_max_bearing: float
    lat: np.ndarray
    lon: np.ndarray
    co: np.ndarray

    @property
    def before_fire(self) -> bool:
        return self.overpass is not None and self.overpass < FIRE_START_UTC

    @property
    def enhancement(self) -> float:
        return self.local["median"] - self.background["median"]

    @property
    def z(self) -> float:
        s = self.background["sigma"]
        return self.enhancement / s if s > 0 else np.nan


def read_s5p(path: Path, verbose: bool) -> S5PResult:
    with netCDF4.Dataset(path) as ds:
        if "PRODUCT" not in ds.groups:
            raise ValueError(f"{path.name}: no PRODUCT group - is this a Sentinel-5P L2 file?")
        grp = ds.groups["PRODUCT"]
        if verbose:
            print(f"    variables in PRODUCT group:\n{describe_variables(grp)}")
        co_name = next((v for v in S5P_CO_VARIABLES if v in grp.variables), None)
        if co_name is None:
            raise KeyError(f"none of {S5P_CO_VARIABLES} in PRODUCT group")
        require_vars(grp, path.name, "latitude", "longitude", "qa_value")
        lat = to_float_array(grp["latitude"])[0]
        lon = to_float_array(grp["longitude"])[0]
        co = to_float_array(grp[co_name])[0]
        qa = to_float_array(grp["qa_value"])[0]
        time_utc = grp["time_utc"][0] if "time_utc" in grp.variables else None

    dist = haversine_km(FIRE_LAT, FIRE_LON, lat, lon)
    nearest = np.unravel_index(np.nanargmin(dist), dist.shape)
    scanline, ground_pixel = int(nearest[0]), int(nearest[1])
    overpass = None
    if time_utc is not None and str(time_utc[scanline]):
        overpass = datetime.fromisoformat(str(time_utc[scanline]).replace("Z", "+00:00"))

    good = (qa > S5P_QA_MIN) & np.isfinite(co)
    co_good = np.where(good, co, np.nan)

    near_mask = dist <= S5P_NEAR_KM
    near_vals = np.where(near_mask, co_good, np.nan)
    if np.isfinite(near_vals).any():
        imax = np.unravel_index(np.nanargmax(near_vals), near_vals.shape)
        mlat, mlon, mdist = float(lat[imax]), float(lon[imax]), float(dist[imax])
        mbear = float(bearing_deg(FIRE_LAT, FIRE_LON, mlat, mlon))
    else:
        mlat = mlon = mdist = mbear = np.nan

    region = dist <= S5P_BG_OUTER_KM
    return S5PResult(
        name=path.name,
        co_variable=co_name,
        overpass=overpass,
        nearest_km=float(dist[nearest]),
        nearest_ground_pixel=ground_pixel,
        nadir_ground_pixel=lat.shape[1] // 2,
        nearest_qa=float(qa[nearest]),
        local=region_stats(co_good[dist <= S5P_LOCAL_KM]),
        near=region_stats(co_good[near_mask]),
        background=region_stats(co_good[(dist >= S5P_BG_INNER_KM) & (dist <= S5P_BG_OUTER_KM)]),
        near_max_lat=mlat, near_max_lon=mlon, near_max_dist=mdist, near_max_bearing=mbear,
        lat=lat[region], lon=lon[region], co=co_good[region],
    )


def fmt_co(x: float) -> str:
    return "   n/a" if not np.isfinite(x) else f"{x * MOL_M2_TO_1E18_MOLEC_CM2:6.3f}"


def check_sentinel5p(data_dir: Path, verbose: bool) -> list[S5PResult]:
    print("\n" + "=" * 78)
    print("SENTINEL-5P CO - is the column over Omiš elevated?")
    print(f"  quality filter qa_value > {S5P_QA_MIN}; CO shown in 1e18 molecules/cm2; "
          f"sigma = robust std (1.4826 x MAD)")
    print(f"  local <= {S5P_LOCAL_KM:.0f} km, near <= {S5P_NEAR_KM:.0f} km, "
          f"background ring {S5P_BG_INNER_KM:.0f}-{S5P_BG_OUTER_KM:.0f} km")
    print("=" * 78)
    files = sorted(data_dir.rglob("S5P_*L2__CO_*.nc"), key=lambda p: product_date(p.name))
    if not files:
        print(f"  No S5P CO files found under {data_dir.resolve()}")
        return []

    results = []
    for f in files:
        print(f"\n  {f.name}")
        try:
            r = read_s5p(f, verbose)
        except (KeyError, ValueError, OSError) as exc:
            print(f"    !! could not read: {exc}")
            continue
        results.append(r)
        when = "BEFORE fire start (baseline)" if r.before_fire else "after fire start"
        print(f"    overpass over Omiš: {fmt_time(r.overpass)}, {when}")
        print(f"    nearest pixel {r.nearest_km:.1f} km from centre, ground_pixel {r.nearest_ground_pixel} "
              f"(nadir ~{r.nadir_ground_pixel}, {abs(r.nearest_ground_pixel - r.nadir_ground_pixel)} off), "
              f"qa {r.nearest_qa:.2f}, variable {r.co_variable}")
        for label, s in (("local", r.local), ("near", r.near), ("background", r.background)):
            print(f"    {label:10s} n={s['n']:5d}  median={fmt_co(s['median'])}  p90={fmt_co(s['p90'])}  "
                  f"max={fmt_co(s['max'])}  sigma={fmt_co(s['sigma'])}")
        if np.isfinite(r.near_max_dist):
            print(f"    highest value within {S5P_NEAR_KM:.0f} km: {fmt_co(r.near['max'])} at "
                  f"{r.near_max_lat:.3f}N {r.near_max_lon:.3f}E ({r.near_max_dist:.0f} km, bearing {r.near_max_bearing:.0f} deg)")

    usable = [r for r in results if r.local["n"] and r.background["n"]]
    if usable:
        print("\n  COMPARISON (local median minus background median, in robust background sigma)")
        for r in usable:
            tag = "baseline" if r.before_fire else "fire    "
            print(f"    {tag}  {product_date(r.name)}  enhancement {fmt_co(r.enhancement)}  ({r.z:+.1f} sigma)  "
                  f"local p90 vs background p90: {fmt_co(r.local['p90'])} vs {fmt_co(r.background['p90'])}")
        for r in results:
            if r not in usable:
                print(f"    {product_date(r.name)}  not enough good-quality pixels locally or in background")

    fire = [r for r in usable if not r.before_fire]
    base = [r for r in usable if r.before_fire]
    fire_signal = any(r.z >= S5P_SIGNAL_SIGMA for r in fire)
    base_quiet = all(r.z < S5P_SIGNAL_SIGMA for r in base)
    if fire_signal and base and base_quiet:
        verdict = f"PASS - fire-day enhancement >= {S5P_SIGNAL_SIGMA:.0f} sigma, baseline below it"
    elif fire_signal and not base:
        verdict = "LIKELY - fire-day enhancement found, but no baseline file to compare against"
    elif fire_signal:
        verdict = "INCONCLUSIVE - baseline is elevated too"
    else:
        verdict = "NO CLEAR SIGNAL over Omiš"
    print("\n  RESULT:", verdict)
    return results

def make_plots(out_dir: Path, s3_results: list[S3ProductResult], s5p_results: list[S5PResult]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n  matplotlib not installed - skipping plots")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    aspect = 1 / np.cos(np.radians(FIRE_LAT))
    print()

    if s5p_results:
        finite = np.concatenate([r.co[np.isfinite(r.co)] for r in s5p_results])
        vmin, vmax = (np.percentile(finite, [2, 98]) * MOL_M2_TO_1E18_MOLEC_CM2) if finite.size else (None, None)
        fig, axes = plt.subplots(1, len(s5p_results), figsize=(6 * len(s5p_results), 5.5), squeeze=False)
        for ax, r in zip(axes[0], s5p_results):
            sc = ax.scatter(r.lon, r.lat, c=r.co * MOL_M2_TO_1E18_MOLEC_CM2, s=6, cmap="viridis", vmin=vmin, vmax=vmax)
            ax.plot(FIRE_LON, FIRE_LAT, marker="*", color="red", markersize=14, markeredgecolor="white")
            label = "baseline" if r.before_fire else "fire day"
            ax.set_title(f"S5P CO, {label}\noverpass {fmt_time(r.overpass)}")
            ax.set_xlabel("longitude")
            ax.set_ylabel("latitude")
            ax.set_aspect(aspect)
            fig.colorbar(sc, ax=ax, label="CO column [1e18 molec/cm2]")
        fig.tight_layout()
        path = out_dir / "s5p_co_comparison.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        print(f"  saved {path}")

    if s3_results:
        fig, (ax_region, ax_zoom) = plt.subplots(1, 2, figsize=(14, 6.5))
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        for k, r in enumerate(s3_results):
            color = colors[k % len(colors)]
            label = f"{r.satellite} {fmt_time(r.when)} - {r.status}"
            fin = r.file("FRP_in.nc")
            pts = fin.context if fin else []
            if pts:
                lats, lons, _ = zip(*pts)
                ax_region.scatter(lons, lats, s=14, color=color, label=label)
            else:
                ax_region.scatter([], [], s=14, color=color, label=label)
            if fin and fin.fire_cluster:
                px = fin.fire_cluster.pixels
                frp = np.array([p.frp_mw for p in px])
                sizes = 10 + 4 * np.sqrt(np.nan_to_num(frp, nan=0.0))
                ax_zoom.scatter([p.lon for p in px], [p.lat for p in px], s=sizes, color=color, alpha=0.6,
                                edgecolor="black", linewidth=0.4,
                                label=f"{r.satellite} {fmt_time(r.when)}: "
                                      f"{fin.fire_cluster.total_frp:.0f} MW")
            if fin:
                for o in fin.other_clusters:
                    ax_zoom.scatter([p.lon for p in o.pixels], [p.lat for p in o.pixels], s=12, color=color,
                                    marker="x", alpha=0.7)
        for ax in (ax_region, ax_zoom):
            ax.plot(FIRE_LON, FIRE_LAT, marker="*", color="red", markersize=14, markeredgecolor="white",
                    linestyle="none", label="fire centre")
            ax.set_aspect(aspect)
            ax.set_xlabel("longitude")
            ax.set_ylabel("latitude")
        theta = np.linspace(0, 2 * np.pi, 200)
        dlat = S3_RADIUS_KM / 111.2
        ax_zoom.plot(FIRE_LON + dlat * aspect * np.sin(theta), FIRE_LAT + dlat * np.cos(theta),
                     color="grey", linestyle="--", linewidth=0.8, label=f"{S3_RADIUS_KM:.0f} km search radius")
        ax_region.set_xlim(FIRE_LON - 3, FIRE_LON + 3)
        ax_region.set_ylim(FIRE_LAT - 2.2, FIRE_LAT + 2.2)
        ax_region.set_title(f"S3 SLSTR MWIR fire pixels within {S3_CONTEXT_KM:.0f} km")
        ax_region.legend(fontsize=7, loc="lower left")
        ax_zoom.set_xlim(FIRE_LON - 0.25, FIRE_LON + 0.25)
        ax_zoom.set_ylim(FIRE_LAT - 0.18, FIRE_LAT + 0.18)
        ax_zoom.set_title("Omiš fire pixels (marker area ~ FRP; x = separate hotspot)")
        ax_zoom.legend(fontsize=7, loc="lower left")
        fig.tight_layout()
        path = out_dir / "s3_fire_pixels.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        print(f"  saved {path}")

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"), help="folder containing the downloads")
    parser.add_argument("--out", type=Path, default=Path("validation_output"), help="folder for plots")
    parser.add_argument("--plots", action="store_true", help="save PNG plots")
    parser.add_argument("--verbose", action="store_true",
                        help="list every Omiš fire pixel and the S5P variables found in each file")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")

    if not args.data_dir.exists():
        sys.exit(f"Data folder not found: {args.data_dir.resolve()}")

    s3_results = check_sentinel3(args.data_dir, args.verbose)
    s5p_results = check_sentinel5p(args.data_dir, args.verbose)
    if args.plots:
        make_plots(args.out, s3_results, s5p_results)


if __name__ == "__main__":
    main()
