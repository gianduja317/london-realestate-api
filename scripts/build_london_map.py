"""
scripts/build_london_map.py
Build data/london_map.json: the outline map of London used by the web app and the PDFs.

Source: ONS Open Geography Portal, "Local Authority Districts (May 2026) Boundaries UK BSC"
(super generalised, 200 m, clipped to the coastline). Open Government Licence v3.0; contains OS data.
The boundaries are clipped at mean high water, so the tidal Thames is the gap between the boroughs.

The map uses a flat local projection of WGS84 longitude / latitude, so any point the app already holds
as lat / long can be placed with two multiplications (see "projection" in the output):

    x = (long - lon0) * kx        y = (lat0 - lat) * ky

Neighbouring boroughs in the generalised file do not share exact vertices, so the river is not taken from
shared edges. Instead the boroughs are painted onto a grid, the mouth of the river is closed by growing them,
and the water left inside London is traced back into one polygon.

Offline only. Needs Pillow (already installed with fpdf2):

    python scripts/build_london_map.py            # uses the cached download when there is one
    python scripts/build_london_map.py --refresh  # download again
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw_official" / "boundaries" / "london_lad_may2026_BSC_wgs84.geojson"
OUT = ROOT / "data" / "london_map.json"

SERVICE = ("https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services/"
           "Local_Authority_Districts_May_2026_Boundaries_UK_BSC/FeatureServer/0/query")
DATASET = "Local Authority Districts (May 2026) Boundaries UK BSC"
PORTAL_ITEM = "https://geoportal.statistics.gov.uk/search?q=Local%20Authority%20Districts%20May%202026%20BSC"
ATTRIBUTION = ("Boundaries: Office for National Statistics, licensed under the Open Government Licence v3.0. "
               "Contains OS data © Crown copyright and database right 2026.")

WIDTH = 1000          # map units across; one unit is about 60 m
PAD = 12              # empty margin around London, in map units
LAT_REF = 51.5        # latitude used for the east-west scale
GRID = 2              # grid cells per map unit when tracing the river
MOUTH_CLOSE = 14      # grow the boroughs by this many map units to close the mouth of the Thames
RIVER_TOLERANCE = 0.5 # simplify the traced river outline to within this many map units


def download() -> None:
    query = urllib.parse.urlencode({"where": "LAD26CD LIKE 'E09%'", "outFields": "LAD26CD,LAD26NM",
                                    "outSR": "4326", "f": "geojson"})
    req = urllib.request.Request(f"{SERVICE}?{query}", headers={"User-Agent": "london-map-build/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = resp.read()
    json.loads(body)                       # fail here, not later, on an error page
    RAW.parent.mkdir(parents=True, exist_ok=True)
    RAW.write_bytes(body)


def rings_of(geometry: dict) -> list:
    polys = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
    return [ring for poly in polys for ring in poly]


def ring_area(pts: list) -> float:
    return sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1])) / 2.0


def ring_centroid(pts: list) -> tuple:
    a = ring_area(pts)
    if abs(a) < 1e-9:
        return pts[0]
    cx = sum((x1 + x2) * (x1 * y2 - x2 * y1) for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1])) / (6 * a)
    cy = sum((y1 + y2) * (x1 * y2 - x2 * y1) for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1])) / (6 * a)
    return cx, cy


def trace_loops(cells: set) -> list:
    """Outlines of a set of grid cells, as closed loops of grid corners."""
    edges = defaultdict(list)
    for x, y in cells:
        for (ax, ay), (bx, by), (nx, ny) in (((x, y), (x + 1, y), (x, y - 1)), ((x + 1, y), (x + 1, y + 1), (x + 1, y)),
                                             ((x + 1, y + 1), (x, y + 1), (x, y + 1)), ((x, y + 1), (x, y), (x - 1, y))):
            if (nx, ny) not in cells:                      # keep only edges with water on one side
                edges[(ax, ay)].append((bx, by))
    loops = []
    while edges:
        start = next(iter(edges))
        loop, cur = [start], start
        while True:
            outs = edges[cur]
            nxt = outs.pop()
            if not outs:
                del edges[cur]
            if nxt == start:
                break
            loop.append(nxt)
            cur = nxt
        loops.append(loop)
    return loops


def simplify(pts: list, tol: float) -> list:
    """Douglas-Peucker on a closed loop (split at its two most distant points along the list)."""
    def dp(seg: list) -> list:
        keep = [False] * len(seg)
        keep[0] = keep[-1] = True
        stack = [(0, len(seg) - 1)]
        while stack:
            i, j = stack.pop()
            (x1, y1), (x2, y2) = seg[i], seg[j]
            length = math.hypot(x2 - x1, y2 - y1) or 1e-12
            worst, at = 0.0, None
            for k in range(i + 1, j):
                d = abs((x2 - x1) * (y1 - seg[k][1]) - (x1 - seg[k][0]) * (y2 - y1)) / length
                if d > worst:
                    worst, at = d, k
            if at is not None and worst > tol:
                keep[at] = True
                stack += [(i, at), (at, j)]
        return [p for p, k in zip(seg, keep) if k]

    far = max(range(len(pts)), key=lambda i: math.dist(pts[0], pts[i]))
    return dp(pts[:far + 1])[:-1] + dp(pts[far:] + pts[:1])[:-1]


def river_polygon(all_rings: list, width: int, height: int) -> list:
    """The tidal Thames inside London: the water between the boroughs, traced from a grid."""
    m = (MOUTH_CLOSE + 4) * GRID                           # spare grid around the map, so the outside stays in one piece
    w, h = width * GRID + 2 * m, height * GRID + 2 * m
    land = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(land)
    for ring in all_rings:
        draw.polygon([(x * GRID + m, y * GRID + m) for x, y in ring], fill=255, outline=255)
    grown = land
    for _ in range(MOUTH_CLOSE * GRID):                    # the river mouth disappears once the banks meet
        grown = grown.filter(ImageFilter.MaxFilter(3))
    outside = grown.copy()
    ImageDraw.floodfill(outside, (0, 0), 128)              # everything reachable from the corner is outside London
    outside = outside.point(lambda v: 255 if v == 128 else 0)
    for _ in range(MOUTH_CLOSE * GRID + 1):                # grow the outside back to London's real edge
        outside = outside.filter(ImageFilter.MaxFilter(3))
    lp, op = land.load(), outside.load()
    water = {(x, y) for y in range(h) for x in range(w) if not lp[x, y] and not op[x, y]}
    loops = trace_loops(water)
    river = max(loops, key=lambda lp_: abs(ring_area(lp_)))  # the rest are slivers between generalised borders
    return [(round((x - m) / GRID, 1), round((y - m) / GRID, 1)) for x, y in simplify(river, RIVER_TOLERANCE * GRID)]


def flat(pts: list) -> list:
    return [v for p in pts for v in p]


def build() -> dict:
    data = json.loads(RAW.read_text(encoding="utf-8"))
    feats = sorted(data["features"], key=lambda f: f["properties"]["LAD26CD"])
    if len(feats) != 33:
        raise SystemExit(f"expected 33 London boroughs, got {len(feats)}")

    lons = [p[0] for f in feats for r in rings_of(f["geometry"]) for p in r]
    lats = [p[1] for f in feats for r in rings_of(f["geometry"]) for p in r]
    cos_ref = math.cos(math.radians(LAT_REF))
    k = (WIDTH - 2 * PAD) / ((max(lons) - min(lons)) * cos_ref)       # map units per degree of latitude
    kx, ky = k * cos_ref, k
    lon0, lat0 = min(lons) - PAD / kx, max(lats) + PAD / ky
    height = int(math.ceil((lat0 - min(lats)) * ky + PAD))

    def project(lon: float, lat: float) -> tuple:
        return int(round((lon - lon0) * kx)), int(round((lat0 - lat) * ky))

    boroughs, all_rings = [], []
    for f in feats:
        rings = []
        for ring in rings_of(f["geometry"]):
            pts = []
            for lon, lat in ring:
                p = project(lon, lat)
                if not pts or pts[-1] != p:
                    pts.append(p)
            if len(pts) > 1 and pts[0] == pts[-1]:
                pts.pop()
            if len(pts) >= 3:
                rings.append(pts)
        rings.sort(key=lambda r: -abs(ring_area(r)))
        cx, cy = ring_centroid(rings[0])
        boroughs.append({"code": f["properties"]["LAD26CD"], "name": f["properties"]["LAD26NM"],
                         "centre": [int(round(cx)), int(round(cy))], "rings": [flat(r) for r in rings]})
        all_rings += rings

    river = river_polygon(all_rings, WIDTH, height)

    return {
        "meta": {
            "dataset": DATASET, "publisher": "Office for National Statistics", "find_it": PORTAL_ITEM,
            "licence": "Open Government Licence v3.0", "attribution": ATTRIBUTION,
            "built": dt.date.today().isoformat(),
            "note": "Tidal Thames drawn from the gap between borough boundaries (clipped at mean high water).",
        },
        "view": {"width": WIDTH, "height": height},
        "projection": {"lon0": round(lon0, 6), "lat0": round(lat0, 6), "kx": round(kx, 3), "ky": round(ky, 3)},
        "river": flat(river),
        "boroughs": boroughs,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--refresh", action="store_true", help="download the boundaries again")
    args = ap.parse_args()
    if args.refresh or not RAW.exists():
        download()
    out = build()
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    n_pts = sum(len(r) // 2 for b in out["boroughs"] for r in b["rings"])
    print(f"{OUT.relative_to(ROOT)}: {len(out['boroughs'])} boroughs, {n_pts} points, "
          f"river {len(out['river']) // 2} points, view {out['view']}, {OUT.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
