"""Command line: `omisfire fetch | build | all`.

fetch  download missing Sentinel-3 / Sentinel-5P products from CDSE (and record their SHA-256),
       then read the Sentinel-2 frame windows from Earth Search into data/interim/s2/
build  process all three sensors and write site/data/
all    fetch, then build

Each stage skips work that is already done.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import DEFAULT_CONFIG, REPO_ROOT, Config, load_config
from .export import (
    check_budget,
    frames_json,
    labels_json,
    s2_json,
    s2_provenance,
    s3_json,
    s3_provenance,
    s5p_json,
    s5p_provenance,
    svg_path,
    timeline_json,
    write_json,
)
from .fetch import cdse, earthsearch
from .frames import make_frames
from .geo import lonlat_to_xy
from .render import density_overlay, severity_overlay, true_colour
from .sentinel2 import burn_severity
from .sentinel3 import STATUS_NOT_COVERED, TOTALS_SOURCE, frp_density, process_sentinel3
from .sentinel5p import process_sentinel5p


@dataclass(frozen=True)
class Paths:
    data: Path
    site_data: Path

    @property
    def s3(self) -> Path:
        return self.data / "raw" / "s3"

    @property
    def s5p(self) -> Path:
        return self.data / "raw" / "s5p"

    @property
    def checksums(self) -> Path:
        return self.data / "raw" / "checksums.json"

    @property
    def s2(self) -> Path:
        return self.data / "interim" / "s2"


def fetch(cfg: Config, paths: Paths) -> None:
    print("Sentinel-3 (CDSE)")
    cdse.fetch_products(list(cfg.s3.products), paths.s3, ".SEN3.zip", paths.checksums)
    print("Sentinel-5P (CDSE)")
    cdse.fetch_products([p.id for p in cfg.s5p.products], paths.s5p, ".nc", paths.checksums)
    # The frames are centred on the fire's reference point, which comes from the Sentinel-3 detections.
    s3 = process_sentinel3(paths.s3, cfg.s3, cfg.event.search_lat, cfg.event.search_lon)
    print("Sentinel-2 (Earth Search)")
    earthsearch.fetch_sentinel2(cfg.s2, make_frames(cfg.frames, s3.ref_lat, s3.ref_lon), paths.s2)


def build(cfg: Config, paths: Paths) -> None:
    out = paths.site_data
    print("Sentinel-3")
    s3 = process_sentinel3(paths.s3, cfg.s3, cfg.event.search_lat, cfg.event.search_lon)
    frames = make_frames(cfg.frames, s3.ref_lat, s3.ref_lon)
    local, regional = frames["local"], frames["regional"]
    print(f"  reference point {s3.ref_lat:.4f} N, {s3.ref_lon:.4f} E")

    print("Sentinel-5P")
    co_days = process_sentinel5p(paths.s5p, cfg.s5p, s3.ref_lat, s3.ref_lon)

    print("Sentinel-2")
    items = {item_id: earthsearch.get_item(cfg.s2, item_id, paths.s2 / "items")
             for item_id in [e.id for e in cfg.s2.local] + list(cfg.s2.regional)}
    s3_pixels = s3.omis_pixels()
    s3_x, s3_y = lonlat_to_xy([p.lon for p in s3_pixels], [p.lat for p in s3_pixels], cfg.frames.crs)
    burn = burn_severity(paths.s2, items, cfg.s2, s3_x, s3_y)
    perimeter_d = svg_path(burn.perimeter, local, min_hole_m2=cfg.s2.min_patch_ha * 10_000)

    print("Images")
    images = {}
    for entry in cfg.s2.local:
        name = f"s2_local_{entry.id.split('_')[2][:8]}.webp"
        size = true_colour(paths.s2 / f"{entry.id}_TCI.tif", out / name, cfg.render)
        images[entry.id] = name
        print(f"  {name} {size:.0f} KB")
    regional_name = f"s2_regional_{cfg.s2.regional[0].split('_')[2][:8]}.webp"
    print(f"  {regional_name} {true_colour(paths.s2 / 'regional_TCI.tif', out / regional_name, cfg.render):.0f} KB")
    upscale = round(burn.transform.a / local.res_m)
    size = severity_overlay(burn.severity, cfg.s2.severity, upscale, out / "s2_severity_local.webp", cfg.render)
    print(f"  s2_severity_local.webp {size:.0f} KB")

    s3_images = {}
    surface = cfg.s3_surface
    grid_shape = local.grid(surface.res_m)[1]
    scale = local.res_m / surface.res_m        # local frame pixels -> surface grid cells
    for p in s3.passes:
        pixels = p.omis.get(TOTALS_SOURCE, [])
        if p.status == STATUS_NOT_COVERED or not pixels:
            continue
        xs, ys = local.lonlat_to_px([px.lon for px in pixels], [px.lat for px in pixels])
        density = frp_density(xs * scale, ys * scale, np.array([px.frp_mw for px in pixels]), grid_shape,
                              surface.res_m, surface.footprint_km, surface.soften_m)
        name = f"s3_frp_{p.time:%Y%m%dT%H%M}.webp"
        size = density_overlay(density, surface, out / name, cfg.render)
        s3_images[p.product_id] = name
        print(f"  {name} {size:.0f} KB, peak {density.max():.0f} MW/km2")

    print("JSON")
    s3_data = s3_json(s3, local, perimeter_d, s3_images, surface)
    s5p_data = s5p_json(co_days, regional)
    s2_data = s2_json(cfg, items, burn, images, "s2_severity_local.webp", perimeter_d)
    s5p_data["background_image"] = regional_name
    s3_data["base_image"] = images[next(e.id for e in cfg.s2.local if e.role == "pre")]
    checksums = cdse.load_checksums(paths.checksums)
    for name, product_file in [(f"{p}.SEN3.zip", paths.s3 / f"{p}.SEN3.zip") for p in cfg.s3.products] + \
                              [(f"{p.id}.nc", paths.s5p / f"{p.id}.nc") for p in cfg.s5p.products]:
        if name not in checksums and product_file.exists():
            checksums[name] = cdse.record_checksum(paths.checksums, product_file)
    provenance = s3_provenance(s3, cfg, checksums) + s5p_provenance(co_days, cfg, checksums) + \
        s2_provenance(cfg, items)

    write_json(out / "frames.json", frames_json(frames))
    write_json(out / "s3.json", s3_data)
    write_json(out / "s5p.json", s5p_data)
    write_json(out / "s2.json", s2_data)
    write_json(out / "timeline.json", timeline_json(cfg, s3_data, s5p_data, s2_data))
    write_json(out / "labels.json", labels_json(cfg, frames))
    write_json(out / "provenance.json", provenance)
    total = check_budget(out, cfg.render.site_max_mb)
    print(f"  site/data is {total:.2f} MB (budget {cfg.render.site_max_mb} MB)")
    print(json.dumps({"burned_ha": s2_data["area_ha"], "s3_inside": s2_data["s3_inside"]}))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="omisfire", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["fetch", "build", "all"])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--site-data", type=Path, default=REPO_ROOT / "site" / "data")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    paths = Paths(args.data_dir, args.site_data)
    if args.stage in ("fetch", "all"):
        fetch(cfg, paths)
    if args.stage in ("build", "all"):
        build(cfg, paths)


if __name__ == "__main__":
    main()
