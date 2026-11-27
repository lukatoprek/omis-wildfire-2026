"""Write site/data/*.json: everything the page shows, in frame pixel coordinates.

All coordinates are rounded to 1 decimal. Times are UTC ISO strings; the page formats them in CEST
from the labels prepared here, so the browser does no projection and no time-zone arithmetic.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from shapely.geometry import MultiPolygon, Polygon

from .config import Config, S3SurfaceConfig
from .frames import Frame, local_in_regional
from .sentinel2 import BurnResult
from .sentinel3 import STATUS_NOT_COVERED, TOTALS_SOURCE, S3Result
from .sentinel5p import COPass

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]


def rnd(value: float, digits: int) -> float:
    """Round, and never write '-0.0'."""
    return round(float(value), digits) + 0.0


def r1(value: float) -> float:
    return rnd(value, 1)


def describe_shift(north_km: float, east_km: float) -> str:
    """'2.7 km south and 0.8 km west' for a move of (north_km, east_km)."""
    ns = f"{abs(north_km):.1f} km {'north' if north_km >= 0 else 'south'}"
    ew = f"{abs(east_km):.1f} km {'east' if east_km >= 0 else 'west'}"
    return f"{ns} and {ew}"


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def local_time(dt: datetime, cfg: Config) -> datetime:
    return dt.astimezone(cfg.event.tz)


def full_label(dt: datetime, cfg: Config) -> str:
    """'13 August 2026, 22:17 CEST', used for screen readers and the legend."""
    t = local_time(dt, cfg)
    return f"{t.day} {MONTHS[t.month - 1]} {t.year}, {t:%H:%M} {cfg.event.tz.tzname(None)}"


def short_date(dt: datetime, cfg: Config) -> str:
    t = local_time(dt, cfg)
    return f"{t.day} {MONTHS[t.month - 1][:3]}"


def legend_time(dt: datetime, cfg: Config) -> str:
    """'13 Aug 2026, 22:17 CEST (20:17 UTC)'."""
    t = local_time(dt, cfg)
    utc = dt.astimezone(timezone.utc)
    return f"{short_date(dt, cfg)} {t.year}, {t:%H:%M} {cfg.event.tz.tzname(None)} ({utc:%H:%M} UTC)"


def svg_path(geometry, frame: Frame, min_hole_m2: float = 0.0) -> str:
    """SVG path data for a (multi)polygon in the frame CRS, in frame pixels.

    Holes smaller than min_hole_m2 are left out of the drawing (single unburned pixels inside the scar
    would otherwise show as white specks); the areas are always computed from the pixels, not this path.
    """
    polygons = list(geometry.geoms) if isinstance(geometry, MultiPolygon) else [geometry]
    parts = []
    for polygon in polygons:
        if not isinstance(polygon, Polygon) or polygon.is_empty:
            continue
        holes = [ring for ring in polygon.interiors if Polygon(ring).area >= min_hole_m2]
        for ring in [polygon.exterior, *holes]:
            xs, ys = frame.xy_to_px(*np.asarray(ring.coords).T)
            points = [f"{r1(x)} {r1(y)}" for x, y in zip(xs[:-1], ys[:-1], strict=True)]
            parts.append("M" + "L".join(points) + "Z")
    return "".join(parts)


def frames_json(frames: dict[str, Frame]) -> dict:
    out = {name: {"w": f.width_px, "h": f.height_px, "res_m": f.res_m, "crs": f.crs,
                  "bounds_m": [r1(v) for v in f.bounds_m()]} for name, f in frames.items()}
    out["local_in_regional"] = local_in_regional(frames["local"], frames["regional"])
    return out


def s3_json(s3: S3Result, local: Frame, perimeter_d: str, images: dict[str, str], surface: S3SurfaceConfig) -> dict:
    size = 1000 / local.res_m   # 1 km in local frame pixels
    passes = []
    corrections = {c.target: c for c in s3.coregistrations}
    for p in s3.passes:
        if p.status == STATUS_NOT_COVERED:
            continue
        co = corrections.get(p.product_id)
        pixels = sorted(p.omis.get(TOTALS_SOURCE, []), key=lambda px: px.frp_mw)
        xs, ys = local.lonlat_to_px([px.lon for px in pixels], [px.lat for px in pixels])
        passes.append({
            "id": p.product_id,
            "sat": p.satellite,
            "time_utc": iso(p.time),
            "status": p.status,
            "n_px": p.n_px,
            "frp_total_mw": None if p.frp_total_mw is None else r1(p.frp_total_mw),
            "frp_max_mw": None if p.frp_max_mw is None else r1(p.frp_max_mw),
            "cloud_pct_10km": None if p.coverage.cloud_fraction is None else round(100 * p.coverage.cloud_fraction),
            "view": "day" if p.coverage.is_day else "night",
            "image": images.get(p.product_id),
            "coregistered": None if co is None else {
                "reference": co.reference[:3].replace("S3", "Sentinel-3"),
                "moved_north_km": round(-co.north_km, 2), "moved_east_km": round(-co.east_km, 2),
                "distance_km": round(co.distance_km, 1), "n_ties": len(co.ties)},
            "pixels": [{"x": r1(x), "y": r1(y), "size": r1(size), "frp_mw": r1(px.frp_mw)}
                       for px, x, y in zip(pixels, np.atleast_1d(xs), np.atleast_1d(ys), strict=True)],
        })
    return {
        "passes": passes,
        "perimeter_path": perimeter_d,
        "surface": {"unit": "MW/km2", "footprint_km": surface.footprint_km, "soften_m": surface.soften_m,
                    "transparent_below": surface.transparent_below, "opaque_at": surface.opaque_at,
                    "max_alpha": surface.max_alpha, "legend_ticks": list(surface.legend_ticks),
                    "stops": [{"value": s.value, "color": s.color} for s in surface.stops]},
    }


def s5p_json(days: list[COPass], regional: Frame) -> dict:
    out = []
    for d in days:
        xs, ys = regional.lonlat_to_px(d.lon_corners, d.lat_corners)
        inside = ((xs.max(axis=1) >= 0) & (xs.min(axis=1) <= regional.width_px)
                  & (ys.max(axis=1) >= 0) & (ys.min(axis=1) <= regional.height_px))
        pixels = [{"points": [[r1(x), r1(y)] for x, y in zip(xs[k], ys[k], strict=True)],
                   "enh": rnd(d.enhancement[k], 2)} for k in np.flatnonzero(inside)]
        out.append({
            "date": d.overpass.strftime("%Y-%m-%d"),
            "time_utc": iso(d.overpass),
            "role": d.role,
            "background_median": rnd(d.background_median, 3),
            "sigma": rnd(d.sigma, 3),
            "local_median": rnd(d.local_median, 3),
            "local_enhancement": rnd(d.local_enhancement, 2),
            "local_max": rnd(d.local_max, 2),
            "z": rnd(d.z, 1),
            "n_local": d.n_local,
            "pixels": pixels,
        })
    return {"unit": "1e18 molecules/cm2", "days": out}


def platform_name(item: dict) -> str:
    platform = item["properties"]["platform"]          # e.g. 'sentinel-2c'
    return "Sentinel-2" + platform[-1].upper()


def s2_json(cfg: Config, items: dict[str, dict], burn: BurnResult, images: dict[str, str],
            severity_image: str, perimeter_d: str) -> dict:
    dates = []
    for entry in cfg.s2.local:
        item = items[entry.id]
        when = datetime.fromisoformat(item["properties"]["datetime"].replace("Z", "+00:00"))
        dates.append({"date": when.strftime("%Y-%m-%d"), "time_utc": iso(when), "role": entry.role,
                      "platform": platform_name(item), "image": images[entry.id]})
    return {
        "dates": dates,
        "severity_image": severity_image,
        "classes": [{"key": c.key, "label": c.label, "lower": c.lower, "color": c.color} for c in cfg.s2.severity],
        "area_ha": {"total": r1(burn.area_total_ha),
                    "by_class": {k: r1(v) for k, v in burn.area_by_class_ha.items()},
                    "ge_027": r1(burn.area_ge_027_ha)},
        "s3_inside": {"n": burn.s3_inside, "of": burn.s3_total},
        "perimeter_path": perimeter_d,
    }


def tick(dt: datetime, label: str, cfg: Config) -> dict:
    return {"time_utc": iso(dt), "label": label, "date_label": short_date(dt, cfg),
            "full_label": full_label(dt, cfg), "legend_time": legend_time(dt, cfg)}


def timeline_json(cfg: Config, s3: dict, s5p: dict, s2: dict) -> dict:
    def hm(text: str) -> str:
        return local_time(datetime.fromisoformat(text.replace("Z", "+00:00")), cfg).strftime("%H:%M")

    def parse(text: str) -> datetime:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))

    ticks = {
        "s3": [tick(parse(p["time_utc"]), hm(p["time_utc"]), cfg) for p in s3["passes"]],
        "s5p": [tick(parse(d["time_utc"]), hm(d["time_utc"]), cfg) for d in s5p["days"]],
        "s2": [tick(parse(d["time_utc"]), short_date(parse(d["time_utc"]), cfg), cfg) for d in s2["dates"]],
    }
    out = {}
    for view, axis in cfg.timeline.items():
        out[view] = {
            "axis": {"start_utc": iso(axis.start), "end_utc": iso(axis.end)},
            "ticks": ticks[view],
            "marks": [{"time_utc": iso(m.time), "label": m.label, "kind": m.kind} for m in axis.marks],
        }
        for t in ticks[view]:
            if not axis.start <= parse(t["time_utc"]) <= axis.end:
                raise ValueError(f"timeline.{view}: tick {t['time_utc']} is outside the axis")
    return out


def labels_json(cfg: Config, frames: dict[str, Frame]) -> dict:
    out: dict[str, list] = {name: [] for name in frames}
    for place in cfg.places:
        for name in place.frames:
            x, y = frames[name].lonlat_to_px(place.lon, place.lat)
            out[name].append({"name": place.name, "x": r1(x), "y": r1(y)})
    return out


def s3_provenance(s3: S3Result, cfg: Config, checksums: dict[str, str]) -> list[dict]:
    rows = []
    corrections = {c.target: c for c in s3.coregistrations}
    for p in s3.passes:
        co = corrections.get(p.product_id)
        if p.status == STATUS_NOT_COVERED:
            used_for = "checked, does not cover the fire"
        else:
            used_for = f"Sentinel-3 view, over the fire at {full_label(p.time, cfg)}"
        rows.append({
            "mission": p.satellite, "instrument": "SLSTR", "product_type": "SL_2_FRP (fire radiative power)",
            "product_id": p.product_id, "collection": cfg.s3.collection,
            "catalogue": "Copernicus Data Space Ecosystem",
            "sensing_start": iso(p.sensing_start), "sensing_end": iso(p.sensing_end),
            "processing_baseline": p.product_id.rsplit("_", 1)[-1],
            "timeliness": "non-time-critical" if "_NT_" in p.product_id else None,
            "access": "OData download",
            "used_for": used_for,
            "sha256": checksums.get(f"{p.product_id}.SEN3.zip"),
            "note": None if co is None else (
                f"Positions moved {describe_shift(-co.north_km, -co.east_km)} to match Sentinel-3B, "
                f"measured on {len(co.ties)} other fires seen by both passes."),
            "coregistration": None if co is None else {
                "reference_product": co.reference, "north_km": round(co.north_km, 3), "east_km": round(co.east_km, 3),
                "ties": [{"lat": round(t.lat, 4), "lon": round(t.lon, 4), "north_km": round(t.north_km, 2),
                          "east_km": round(t.east_km, 2)} for t in co.ties]},
        })
    return rows


def s5p_provenance(days: list[COPass], cfg: Config, checksums: dict[str, str]) -> list[dict]:
    rows = []
    for d in days:
        parts = d.product_id.split("_")       # S5P OFFL L2 _ CO ... start end orbit collection processor production
        start, end, processor = parts[-6], parts[-5], parts[-2]
        role = "before the fire" if d.role == "before" else "fire day"
        rows.append({
            "mission": "Sentinel-5P", "instrument": "TROPOMI", "product_type": "L2__CO____ (carbon monoxide)",
            "product_id": d.product_id, "collection": cfg.s5p.collection,
            "catalogue": "Copernicus Data Space Ecosystem",
            "sensing_start": iso(datetime.strptime(start, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)),
            "sensing_end": iso(datetime.strptime(end, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)),
            "processing_baseline": ".".join(processor[i:i + 2] for i in (0, 2, 4)),
            "timeliness": "offline" if "_OFFL_" in d.product_id else None,
            "access": "OData download",
            "used_for": f"Sentinel-5P view, {role}",
            "sha256": checksums.get(f"{d.product_id}.nc"),
            "note": None,
        })
    return rows


def s2_provenance(cfg: Config, items: dict[str, dict]) -> list[dict]:
    uses: dict[str, list[str]] = {}
    role_text = {"pre": "before the fire, burn severity", "morning_after": "the morning after",
                 "post": "after the fire, burn severity"}
    for entry in cfg.s2.local:
        uses.setdefault(entry.id, []).append(f"Sentinel-2 view, {role_text.get(entry.role, entry.role)}")
    for item_id in cfg.s2.regional:
        uses.setdefault(item_id, []).append("Sentinel-5P view background")
    rows = []
    for item_id, used in uses.items():
        item = items[item_id]
        props = item["properties"]
        when = iso(datetime.fromisoformat(props["datetime"].replace("Z", "+00:00")))
        rows.append({
            "mission": platform_name(item), "instrument": "MSI", "product_type": "L2A (surface reflectance)",
            "product_id": props["s2:product_uri"].removesuffix(".SAFE"), "collection": cfg.s2.collection,
            "catalogue": "Element84 Earth Search",
            "sensing_start": when, "sensing_end": when,
            "processing_baseline": props.get("s2:processing_baseline"),
            "timeliness": None,
            "access": f"public COG, windowed read of item {item_id}",
            "used_for": "; ".join(used),
            "sha256": None,
            "note": None,
        })
    return rows


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def check_budget(directory: Path, max_mb: float) -> float:
    """Total size of the site data in MB; fail if it is over the budget."""
    total = sum(f.stat().st_size for f in directory.rglob("*") if f.is_file()) / 1024 / 1024
    if total > max_mb:
        raise ValueError(f"site data is {total:.2f} MB, over the {max_mb} MB budget")
    return total
