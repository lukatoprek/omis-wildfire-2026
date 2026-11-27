"""Generate the two star-field tiles behind the map stage (site/stars-a.svg, site/stars-b.svg).

Decoration only: small static specks on the dark band. Two tiles of unrelated sizes are layered
in CSS so the pattern never visibly repeats. A fixed seed keeps the output identical on every run.

    python scripts/make_stars.py
"""

import random
from pathlib import Path

SITE = Path(__file__).resolve().parents[1] / "site"


def tile(path: Path, width: int, height: int, count: int, seed: int) -> None:
    rng = random.Random(seed)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
             f'viewBox="0 0 {width} {height}">']
    for _ in range(count):
        x, y = rng.uniform(0, width), rng.uniform(0, height)
        bright = rng.random() < 0.08                       # a few slightly brighter stars
        r = rng.uniform(0.9, 1.3) if bright else rng.uniform(0.4, 0.85)
        a = rng.uniform(0.45, 0.6) if bright else rng.uniform(0.15, 0.45)
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.2f}" fill="#fff" fill-opacity="{a:.2f}"/>')
    parts.append("</svg>")
    path.write_text("".join(parts), encoding="utf-8")


if __name__ == "__main__":
    tile(SITE / "stars-a.svg", 997, 613, 26, 2026)
    tile(SITE / "stars-b.svg", 1301, 787, 22, 813)
