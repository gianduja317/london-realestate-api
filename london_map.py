"""
london_map.py
The outline map of London (33 boroughs and the tidal Thames) shared by the web app and the PDFs.

data/london_map.json is built offline by scripts/build_london_map.py from ONS borough boundaries
(Open Government Licence v3.0). It is about 20 KB, so it is held in memory as parsed rings plus the raw
bytes that /web/london-map.json serves.

The map is a flat local projection of longitude / latitude, so any place the app already knows as
lat / long is drawn with `project()`. Postcode districts have no open boundary data, so they are drawn
as points; only boroughs are drawn as areas.

Street-level detail is left to a link that opens Google Maps (`google_maps_url`). Only the postcode district
or borough name goes into that link, never the full postcode a visitor typed.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import quote_plus

DATA_DIR = Path(__file__).resolve().parent / "data"
MAP_FILE = "london_map.json"

LAND = (241, 239, 234)        # boroughs
WATER = (191, 217, 232)       # the Thames
EDGE = (255, 255, 255)        # lines between boroughs
NAME = (130, 142, 160)        # borough names on zoomed maps
FRAME = (203, 213, 225)       # outline of a zoomed map
GOOGLE_MAPS_SEARCH = "https://www.google.com/maps/search/?api=1&query="

Point = Tuple[float, float]
RGB = Tuple[int, int, int]


def google_maps_url(place: str) -> str:
    """Link that opens Google Maps on a postcode district ("E3") or a borough name."""
    return GOOGLE_MAPS_SEARCH + quote_plus(f"{place}, London, UK")


def _pairs(flat: List[float]) -> List[Point]:
    return list(zip(flat[0::2], flat[1::2]))


class LondonMap:
    def __init__(self) -> None:
        self.loaded = False
        self.error: Optional[str] = None
        self.body = b""                                   # the file as served to the browser
        self.meta: Dict[str, Any] = {}
        self.width = self.height = 0
        self.projection: Dict[str, float] = {}
        self.river: List[Point] = []
        self.boroughs: List[Dict[str, Any]] = []          # code, name, centre, rings

    def load(self, data_dir: Path = DATA_DIR) -> None:
        """Optional data: if the file is missing or broken the app runs without maps."""
        self.__init__()
        try:
            body = (Path(data_dir) / MAP_FILE).read_bytes()
            d = json.loads(body)
            self.meta = d["meta"]
            self.width, self.height = int(d["view"]["width"]), int(d["view"]["height"])
            self.projection = {k: float(d["projection"][k]) for k in ("lon0", "lat0", "kx", "ky")}
            self.river = _pairs(d["river"])
            self.boroughs = [{"code": b["code"], "name": b["name"], "centre": tuple(b["centre"]),
                              "rings": [_pairs(r) for r in b["rings"]]} for b in d["boroughs"]]
            self.body = body
            self.loaded = True
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.error = f"{type(exc).__name__}: {exc}"

    def project(self, lat: Optional[float], lon: Optional[float]) -> Optional[Point]:
        """Map position of a WGS84 point, or None when it falls outside the drawing."""
        if not self.loaded or lat is None or lon is None:
            return None
        p = self.projection
        x, y = (float(lon) - p["lon0"]) * p["kx"], (p["lat0"] - float(lat)) * p["ky"]
        return (x, y) if 0 <= x <= self.width and 0 <= y <= self.height else None

    def centre_of(self, code: str) -> Optional[Point]:
        for b in self.boroughs:
            if b["code"] == code:
                return b["centre"]
        return None

    def health(self) -> Dict[str, Any]:
        return {"loaded": self.loaded, "error": self.error, "boroughs": len(self.boroughs),
                "dataset": self.meta.get("dataset")}

    @property
    def units_per_km(self) -> float:
        return self.projection["ky"] / 111.2 if self.loaded else 0.0

    def draw(self, pdf, x: float, y: float, w: float, fills: Optional[Dict[str, RGB]] = None,
             marks: Iterable[Dict[str, Any]] = (), view: Optional[Tuple[float, float, float]] = None,
             h: Optional[float] = None, names: bool = False) -> float:
        """Draw the map on an fpdf2 page with its top-left corner at (x, y) mm and width w mm.

        fills: borough code -> colour. marks: dicts with either "lat" and "long" or a borough "code", plus
        "rgb", "r" (radius in mm) and an optional short "label" printed in white inside the dot.
        view: (centre x, centre y, width) in map units to show only part of London, in a frame w by h mm;
        without it the whole of London is drawn and h follows from w. names: print borough names (zoomed views).
        Returns the height used in mm (0 when the map is not loaded).
        """
        if not self.loaded:
            return 0.0
        fills = fills or {}
        if view:
            s = w / view[2]
            h = h or w * self.height / self.width
            ox, oy = view[0] - view[2] / 2, view[1] - h / s / 2
        else:
            s, ox, oy = w / self.width, 0.0, 0.0
            h = self.height * s

        def at(p: Point) -> Point:
            return x + (p[0] - ox) * s, y + (p[1] - oy) * s

        def inside(p: Point, pad: float = 0.0) -> bool:
            return x + pad <= p[0] <= x + w - pad and y + pad <= p[1] <= y + h - pad

        with pdf.rect_clip(x=x, y=y, w=w, h=h):
            pdf.set_fill_color(*WATER)
            pdf.polygon([at(p) for p in self.river], style="F")
            pdf.set_draw_color(*EDGE)
            pdf.set_line_width(0.25 if view else 0.15)
            for b in self.boroughs:
                pdf.set_fill_color(*fills.get(b["code"], LAND))
                for ring in b["rings"]:
                    pdf.polygon([at(p) for p in ring], style="DF")
            placed = []                                   # (mark, centre, radius) of every dot that will be drawn
            for m in marks:
                pos = self.centre_of(m["code"]) if m.get("code") else self.project(m.get("lat"), m.get("long"))
                if pos is not None and inside(at(pos)):
                    placed.append((m, at(pos), float(m.get("r", 1.4))))
            if names:                                     # borough names, wherever one fits clear of dots and of each other
                pdf.set_font(style="", size=5.2)
                pdf.set_text_color(*NAME)
                taken = [(cx - r - 0.6, cy - r - 0.6, cx + r + 0.6, cy + r + 0.6) for _, (cx, cy), r in placed]
                for b in self.boroughs:
                    cx, cy = at(b["centre"])
                    half = pdf.get_string_width(b["name"]) / 2 + 0.6
                    box = (cx - half, cy - 1.7, cx + half, cy + 1.7)
                    if not (inside((box[0], box[1])) and inside((box[2], box[3]))):
                        continue
                    if any(box[0] < t[2] and t[0] < box[2] and box[1] < t[3] and t[1] < box[3] for t in taken):
                        continue
                    taken.append(box)
                    pdf.set_xy(cx - half, cy - 1.5)
                    pdf.cell(2 * half, 3, b["name"], align="C")
            for m, (cx, cy), r in placed:
                pdf.set_fill_color(255, 255, 255)
                pdf.ellipse(cx - r - 0.35, cy - r - 0.35, 2 * r + 0.7, 2 * r + 0.7, style="F")
                pdf.set_fill_color(*m["rgb"])
                pdf.ellipse(cx - r, cy - r, 2 * r, 2 * r, style="F")
                if m.get("label"):
                    pdf.set_font(style="B", size=max(4.5, r * 3.4))
                    pdf.set_text_color(255, 255, 255)
                    pdf.set_xy(cx - r, cy - r)
                    pdf.cell(2 * r, 2 * r, str(m["label"]), align="C")
        if view:                                          # a frame shows that this is a cut-out, not all of London
            pdf.set_draw_color(*FRAME)
            pdf.set_line_width(0.2)
            pdf.rect(x, y, w, h)
        return h


maps = LondonMap()
