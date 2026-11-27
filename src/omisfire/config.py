"""Load config/omis.toml into frozen dataclasses.

Every product ID, threshold and fixed fact lives in the TOML file; the code reads it from here
so that no number in the processing modules is a magic constant.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "omis.toml"


def parse_utc(text: str) -> datetime:
    """Parse an ISO 8601 UTC string such as '2026-08-13T18:15:00Z'."""
    value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if value.tzinfo is None:
        raise ValueError(f"time without timezone: {text}")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True)
class Place:
    name: str
    lat: float
    lon: float
    frames: tuple[str, ...]


@dataclass(frozen=True)
class Event:
    fire_reported: datetime
    no_active_flame: datetime
    tz: timezone
    search_lat: float
    search_lon: float


@dataclass(frozen=True)
class References:
    seacras_ha: float
    seacras_url: str
    hvz_ha: float


@dataclass(frozen=True)
class CoregistrationSpec:
    target: str
    tie_frames: tuple[str, ...]
    reference: str
    match_km: float
    min_cluster_mw: float
    min_ties: int


@dataclass(frozen=True)
class S3Config:
    collection: str
    search_radius_km: float
    cluster_link_km: float
    coverage_max_km: float
    cloud_window_km: float
    cloudy_fraction: float
    residual_fraction_of_peak: float
    products: tuple[str, ...]
    coregistration: tuple[CoregistrationSpec, ...] = ()


@dataclass(frozen=True)
class S5PProduct:
    id: str
    role: str


@dataclass(frozen=True)
class S5PConfig:
    collection: str
    co_variable: str
    qa_min: float
    local_radius_km: float
    background_inner_km: float
    background_outer_km: float
    products: tuple[S5PProduct, ...]


@dataclass(frozen=True)
class SeverityClass:
    key: str
    label: str
    lower: float
    color: str


@dataclass(frozen=True)
class S2Item:
    id: str
    role: str


@dataclass(frozen=True)
class S2Config:
    stac_url: str
    collection: str
    mask_scl_classes: tuple[int, ...]
    dark_nir_max: float
    burned_min_dnbr: float
    min_patch_ha: float
    s3_buffer_km: float
    perimeter_simplify_m: float
    pixel_area_ha: float
    local: tuple[S2Item, ...]
    regional: tuple[str, ...]
    severity: tuple[SeverityClass, ...]


@dataclass(frozen=True)
class FrameSpec:
    width_km: float
    height_km: float
    res_m: float

    @property
    def width_px(self) -> int:
        return round(self.width_km * 1000 / self.res_m)

    @property
    def height_px(self) -> int:
        return round(self.height_km * 1000 / self.res_m)


@dataclass(frozen=True)
class FramesConfig:
    crs: str
    local: FrameSpec
    regional: FrameSpec
    snap_m: float


@dataclass(frozen=True)
class SurfaceStop:
    value: float
    color: str


@dataclass(frozen=True)
class S3SurfaceConfig:
    res_m: float
    footprint_km: float
    soften_m: float
    transparent_below: float
    opaque_at: float
    max_alpha: float
    legend_ticks: tuple[float, ...]
    stops: tuple[SurfaceStop, ...]


@dataclass(frozen=True)
class RenderConfig:
    webp_quality: int
    scene_max_kb: float
    site_max_mb: float
    regional_nodata_color: str


@dataclass(frozen=True)
class Mark:
    time: datetime
    label: str
    kind: str


@dataclass(frozen=True)
class TimelineAxis:
    start: datetime
    end: datetime
    marks: tuple[Mark, ...]


@dataclass(frozen=True)
class Config:
    event: Event
    references: References
    places: tuple[Place, ...]
    s3: S3Config
    s5p: S5PConfig
    s2: S2Config
    frames: FramesConfig
    s3_surface: S3SurfaceConfig
    render: RenderConfig
    timeline: dict[str, TimelineAxis]


def _timeline(raw: dict) -> TimelineAxis:
    marks = tuple(Mark(parse_utc(m["time_utc"]), m["label"], m["kind"]) for m in raw.get("marks", []))
    for mark in marks:
        if mark.kind not in ("event", "day"):
            raise ValueError(f"timeline mark kind must be 'event' or 'day', got {mark.kind!r}")
    return TimelineAxis(parse_utc(raw["start_utc"]), parse_utc(raw["end_utc"]), marks)


def load_config(path: Path = DEFAULT_CONFIG) -> Config:
    """Read and validate the TOML configuration."""
    with open(path, "rb") as f:
        raw = tomllib.load(f)

    ev = raw["event"]
    tz = timezone(timedelta(hours=ev["display_tz_offset_hours"]), ev["display_tz_name"])
    event = Event(parse_utc(ev["fire_reported_utc"]), parse_utc(ev["no_active_flame_utc"]), tz,
                  float(ev["search_lat"]), float(ev["search_lon"]))

    s3 = raw["sentinel3"]
    s5p = raw["sentinel5p"]
    s2 = raw["sentinel2"]
    severity = tuple(SeverityClass(c["key"], c["label"], float(c["lower"]), c["color"]) for c in s2["severity"])
    if [c.lower for c in severity] != sorted(c.lower for c in severity):
        raise ValueError("severity classes must be listed in increasing order")
    if severity[0].lower != s2["burned_min_dnbr"]:
        raise ValueError("the lowest severity class must start at burned_min_dnbr")

    fr = raw["frames"]
    config = Config(
        event=event,
        references=References(**raw["references"]),
        places=tuple(Place(p["name"], p["lat"], p["lon"], tuple(p["frames"])) for p in raw["places"]),
        s3=S3Config(**{**s3, "products": tuple(s3["products"]),
                       "coregistration": tuple(CoregistrationSpec(**{**c, "tie_frames": tuple(c["tie_frames"])})
                                               for c in s3.get("coregistration", []))}),
        s5p=S5PConfig(**{**s5p, "products": tuple(S5PProduct(**p) for p in s5p["products"])}),
        s2=S2Config(
            **{k: v for k, v in s2.items() if k not in ("local", "regional", "severity", "mask_scl_classes")},
            mask_scl_classes=tuple(s2["mask_scl_classes"]),
            local=tuple(S2Item(**i) for i in s2["local"]),
            regional=tuple(s2["regional"]),
            severity=severity,
        ),
        frames=FramesConfig(fr["crs"], FrameSpec(**fr["local"]), FrameSpec(**fr["regional"]), fr["snap_m"]),
        s3_surface=S3SurfaceConfig(**{**raw["s3_surface"],
                                      "legend_ticks": tuple(raw["s3_surface"]["legend_ticks"]),
                                      "stops": tuple(SurfaceStop(**s) for s in raw["s3_surface"]["stops"])}),
        render=RenderConfig(**raw["render"]),
        timeline={name: _timeline(axis) for name, axis in raw["timeline"].items()},
    )
    for name in ("s3", "s5p", "s2"):
        if name not in config.timeline:
            raise ValueError(f"missing [timeline.{name}]")
    return config
