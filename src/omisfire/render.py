"""Raster images for the site: true colour cut to the frames, and the burn-severity overlay."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from PIL import Image

from .config import RenderConfig, S3SurfaceConfig, SeverityClass


def hex_to_rgb(color: str) -> tuple[int, int, int]:
    color = color.lstrip("#")
    return int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16)


def save_webp(image: Image.Image, path: Path, cfg: RenderConfig, lossless: bool = False) -> float:
    """Write a WebP and return its size in KB; fail if it is over the per-scene budget."""
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, "WEBP", quality=cfg.webp_quality, lossless=lossless, method=6)
    size_kb = path.stat().st_size / 1024
    if size_kb > cfg.scene_max_kb:
        raise ValueError(f"{path.name} is {size_kb:.0f} KB, over the {cfg.scene_max_kb:.0f} KB budget")
    return size_kb


def true_colour(tif: Path, out: Path, cfg: RenderConfig) -> float:
    """An 8-bit true-colour GeoTIFF (already on the frame grid) as WebP; no-data filled with a neutral colour."""
    with rasterio.open(tif) as src:
        rgb = src.read().transpose(1, 2, 0)
    empty = (rgb == 0).all(axis=2)
    rgb[empty] = hex_to_rgb(cfg.regional_nodata_color)
    return save_webp(Image.fromarray(rgb, "RGB"), out, cfg)


def severity_overlay(severity: np.ndarray, classes: tuple[SeverityClass, ...], upscale: int, out: Path,
                     cfg: RenderConfig) -> float:
    """RGBA image of the severity classes on transparent, enlarged by an integer factor (nearest neighbour).

    Saved lossless: the image holds only a handful of flat colours, and lossy alpha would blur the class edges.
    """
    palette = np.zeros((len(classes) + 1, 4), dtype=np.uint8)
    for i, c in enumerate(classes):
        palette[i + 1] = (*hex_to_rgb(c.color), 255)
    rgba = palette[severity]
    rgba = np.repeat(np.repeat(rgba, upscale, axis=0), upscale, axis=1)
    return save_webp(Image.fromarray(rgba, "RGBA"), out, cfg, lossless=True)


def density_overlay(density: np.ndarray, surface: S3SurfaceConfig, out: Path, cfg: RenderConfig) -> float:
    """RGBA image of a fire radiative power density surface (MW/km2), colour and opacity on a log scale."""
    log_d = np.log10(np.clip(density, 1e-6, None))
    stop_v = np.log10([s.value for s in surface.stops])
    stop_rgb = np.array([hex_to_rgb(s.color) for s in surface.stops], dtype=float)
    rgb = np.stack([np.interp(log_d, stop_v, stop_rgb[:, k]) for k in range(3)], axis=-1)
    lo, hi = np.log10(surface.transparent_below), np.log10(surface.opaque_at)
    alpha = np.clip((log_d - lo) / (hi - lo), 0, 1) * surface.max_alpha
    rgba = np.dstack([rgb, alpha * 255]).round().astype(np.uint8)
    return save_webp(Image.fromarray(rgba, "RGBA"), out, cfg)
