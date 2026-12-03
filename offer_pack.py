"""
offer_pack.py
London Offer Pack: the paid, 3-page PDF for one home a buyer is considering.

    Page 1  Offer range       typical £ range for this home (nearby P25-P75 £/m² x floor area),
                              where the asking price sits, confidence, £/m² table
    Page 2  Market context    yearly £/m² trend (flats vs houses), London percentiles,
                              cheaper outward codes with similar transport, crime and EPC
    Page 3  Questions         6-10 questions for the estate agent, planned 2030 EPC C standard
                              for rented homes, method and limits, disclaimer, attribution

Licence-safe by construction: every figure is an aggregate (quartiles over at least three sales per
postcode, pooled across postcodes, or outward-code statistics). No address, sale date/price pair or
other record-level data is read or printed.

The engine (``compute``) returns a plain dict so it can be tested without rendering the PDF.
"""
from __future__ import annotations

import datetime as dt
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
FONT_REGULAR = STATIC_DIR / "fonts" / "DejaVuSans.ttf"
FONT_BOLD = STATIC_DIR / "fonts" / "DejaVuSans-Bold.ttf"

PRODUCT_NAME = "London Offer Pack"
APP_TITLE = "London Property & ESG Risk Checker"
DISCLAIMER = "For informational purposes only. Not a formal RICS valuation or financial advice."
IMD_N_LSOA = 33755

TYPE_SINGULAR = {"flat": "flat", "house": "house"}
TYPE_PLURAL = {"flat": "flats and maisonettes", "house": "houses"}
CONF_LABEL = {2: "High", 1: "Medium", 0: "Low"}
EPC_BANDS = "ABCDEFG"
EPC_C_MIN_SCORE = 69            # SAP 69-80 = band C

ALT_MIN_SALES = 20
ALT_PTAL_TOL = 0.75
ALT_CRIME_TOL = 0.10
ALT_EPC_TOL = 3.0
ALT_MAX = 5
FLOOR_AREA_FLAG = 0.25
NEWBUILD_FLAG = 0.25
TREND_MIN_SALES = 5


class OfferPackError(Exception):
    status_code = 422


class OfferPackNotFound(OfferPackError):
    status_code = 404


# ---------------------------------------------------------------------------
# Yearly trend (data/london_trend.parquet: level, key, ptype, year, median_priceper, n)
# ---------------------------------------------------------------------------
class Trend:
    def __init__(self) -> None:
        self.series: Dict[Tuple[str, str, str], List[Tuple[int, float, int]]] = {}
        self.loaded = False
        self.error: Optional[str] = None

    def load(self, path: Path) -> None:
        try:
            import pyarrow.parquet as pq

            d = pq.read_table(path).to_pydict()
            series: Dict[Tuple[str, str, str], List[Tuple[int, float, int]]] = {}
            for lv, k, t, y, m, n in zip(d["level"], d["key"], d["ptype"], d["year"], d["median_priceper"], d["n"]):
                series.setdefault((lv, k, t), []).append((int(y), float(m), int(n)))
            for v in series.values():
                v.sort()
            self.series, self.loaded, self.error = series, True, None
        except Exception as exc:  # the free app keeps working without the trend file
            self.series, self.loaded, self.error = {}, False, f"{type(exc).__name__}: {exc}"

    def get(self, level: str, key: str, ptype: str, min_n: int = 1) -> List[Tuple[int, float, int]]:
        return [p for p in self.series.get((level, key, ptype), []) if p[2] >= min_n]


trend = Trend()


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
def _g(rec: Optional[Dict[str, Any]], col: str) -> Optional[float]:
    if not rec:
        return None
    v = rec.get(col)
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def _round_price(x: float) -> int:
    step = 5000 if x >= 1_000_000 else 1000
    return int(round(x / step) * step)


def _haversine_km(a_lat, a_lon, b_lat, b_lon) -> Optional[float]:
    if None in (a_lat, a_lon, b_lat, b_lon):
        return None
    p1, p2 = math.radians(a_lat), math.radians(b_lat)
    dp, dl = p2 - p1, math.radians(b_lon - a_lon)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def _benchmark(pc_rec, out_rec, t: str, outward: str) -> dict:
    if pc_rec and _g(pc_rec, f"nb_p50_{t}") is not None:
        fb = bool(_g(pc_rec, f"nb_is_fallback_{t}"))
        b = {
            "p25": _g(pc_rec, f"nb_p25_{t}"), "p50": _g(pc_rec, f"nb_p50_{t}"), "p75": _g(pc_rec, f"nb_p75_{t}"),
            "confidence": int(_g(pc_rec, f"nb_confidence_{t}") or 0), "fallback": fb,
            "n_sales": int(_g(pc_rec, f"nb_n_sales_{t}") or 0),
            "n_postcodes": int(_g(pc_rec, f"nb_n_postcodes_{t}") or 0),
            "radius_m": _g(pc_rec, f"nb_radius_m_{t}"),
        }
        if fb:
            b.update(n_sales=int(_g(out_rec, f"n_tx_3y_{t}") or 0), n_postcodes=None, radius_m=None)
        return b
    if out_rec and _g(out_rec, f"pp_p50_{t}") is not None:
        return {"p25": _g(out_rec, f"pp_p25_{t}"), "p50": _g(out_rec, f"pp_p50_{t}"),
                "p75": _g(out_rec, f"pp_p75_{t}"), "confidence": 0, "fallback": True,
                "n_sales": int(_g(out_rec, f"n_tx_3y_{t}") or 0), "n_postcodes": None, "radius_m": None}
    raise OfferPackNotFound(f"Not enough recent {TYPE_PLURAL[t]} sales in {outward} to build an Offer Pack.")


def _confidence_reason(b: dict, t: str, outward: str, window: str) -> str:
    if b["fallback"]:
        return (f"Too few recent {TYPE_PLURAL[t]} sales in postcodes near this one, so the range uses all "
                f"{b['n_sales']:,} {TYPE_SINGULAR[t]} sales in {outward} ({window}). Treat it as a broad guide.")
    spread = (b["p75"] - b["p25"]) / b["p50"] if b["p50"] else None
    txt = (f"{b['n_sales']:,} recent {TYPE_SINGULAR[t]} sales pooled from {b['n_postcodes']} nearby postcodes "
           f"within {b['radius_m']:,.0f} m ({window})")
    if spread is not None:
        txt += f"; the middle half of £/m² spans {spread:.0%} of the median"
    rule = {2: ". High = at least 30 sales within 800 m and a spread of 25% or less.",
            1: ". Medium = at least 15 sales within 1.5 km.",
            0: ". Low = fewer than 15 sales within 1.5 km."}[b["confidence"]]
    return txt + rule


def _position(asking_ppsqm: float, b: dict) -> Tuple[str, str]:
    if asking_ppsqm < b["p25"]:
        return "below", "below the typical range (under the lower quartile)"
    if asking_ppsqm <= b["p50"]:
        return "lower_half", "in the lower half of the typical range"
    if asking_ppsqm <= b["p75"]:
        return "upper_half", "in the upper half of the typical range"
    return "above", "above the typical range (over the upper quartile)"


PERCENTILE_METRICS = [
    # (column, label, source: "site" = postcode if available, "market" = outward)
    ("ptal_mean", "Public transport access (PTAL)", "site"),
    ("crime_total_mean", "Low recorded crime", "site"),
    ("burglary_mean", "Low burglary", "site"),
    ("pm25_mean", "Clean air (PM2.5)", "site"),
    ("epc_current_eff_mean", "Energy efficiency of local homes", "site"),
    ("imd", "Low deprivation (IoD2025)", "site"),
    ("cagr_5y_pct", "5-year £/m² growth (outward code)", "market"),
    ("price_iqr_ratio_3y", "Price consistency (outward code)", "market"),
]


_alt_cache: Dict[str, Any] = {"id": None, "rows": []}


def _outward_records(store) -> List[Tuple[str, Dict[str, Any]]]:
    if _alt_cache["id"] != id(store.scorer):
        _alt_cache.update(id=id(store.scorer),
                          rows=[(k, store.get("outward", k)) for k in sorted(store.index.get("outward", {}))])
    return _alt_cache["rows"]


def _alternatives(store, out_rec, outward: str, t: str, b: dict, area: float) -> List[dict]:
    tgt_ptal, tgt_crime, tgt_epc = (_g(out_rec, "ptal_mean"), _g(out_rec, "crime_total_mean"),
                                    _g(out_rec, "epc_current_eff_mean"))
    tlat, tlon = _g(out_rec, "lat"), _g(out_rec, "long")
    out = []
    for key, r in _outward_records(store):
        if key == outward or (_g(r, f"n_tx_3y_{t}") or 0) < ALT_MIN_SALES:
            continue
        p50 = _g(r, f"pp_p50_{t}")
        if p50 is None or p50 >= b["p50"]:
            continue
        ptal, crime, epc = _g(r, "ptal_mean"), _g(r, "crime_total_mean"), _g(r, "epc_current_eff_mean")
        if tgt_ptal is not None and (ptal is None or abs(ptal - tgt_ptal) > ALT_PTAL_TOL):
            continue
        if tgt_crime is not None and (crime is None or crime > tgt_crime * (1 + ALT_CRIME_TOL)):
            continue
        if tgt_epc is not None and (epc is None or epc < tgt_epc - ALT_EPC_TOL):
            continue
        out.append({
            "outward_code": key, "median_price_per_sqm": round(p50), "saving_gbp": _round_price((b["p50"] - p50) * area),
            "saving_pct": round((p50 / b["p50"] - 1) * 100, 1), "ptal": None if ptal is None else round(ptal, 1),
            "crime_per_year": None if crime is None else round(crime), "epc_efficiency": None if epc is None else round(epc, 1),
            "sales_3y": int(_g(r, f"n_tx_3y_{t}") or 0),
            "distance_km": None if (d := _haversine_km(tlat, tlon, _g(r, "lat"), _g(r, "long"))) is None else round(d, 1),
        })
    out.sort(key=lambda a: (-a["saving_gbp"], a["outward_code"]))
    return out[:ALT_MAX]


def _questions(ctx: dict) -> List[dict]:
    """Rule-based, all phrased as questions. Each item: topic, question, why."""
    t, b, inp = ctx["type"], ctx["benchmark"], ctx["input"]
    q: List[dict] = []

    def add(topic, question, why):
        q.append({"topic": topic, "question": question, "why": why})

    pos = ctx["position"]["band"]
    if pos == "above":
        add("Price", "Which recent sold prices (not asking prices) for similar homes nearby support this asking "
                     "price, and what features justify paying more per m² than most nearby sales?",
            "The asking price per m² is above the upper quartile of recent nearby sales.")
    elif pos == "below":
        add("Price", "Is there a reason the asking price is below most nearby sales per m², such as condition, "
                     "lease length, a structural issue, or a need for a quick sale?",
            "The asking price per m² is below the lower quartile of recent nearby sales.")
    else:
        add("Price", "Which recent sold prices for similar homes nearby was the asking price based on, and has it "
                     "been reduced since the property was listed?",
            "Knowing the agent's own comparables helps you test the range on page 1.")

    fa_ref = ctx["floor_area_reference"]
    if fa_ref and inp["floor_area"] > fa_ref * (1 + FLOOR_AREA_FLAG):
        add("Floor area", "Where does the stated floor area come from (EPC, measured survey or floor plan), and "
                          "does it include any loft, basement, garage or outbuilding space?",
            f"{inp['floor_area']:.0f} m² is more than 25% above the typical {fa_ref:.0f} m² for "
            f"{TYPE_PLURAL[t]} here, so £/m² comparisons depend on how it was measured.")

    tenure = inp.get("tenure")
    if t == "flat" or tenure in ("leasehold", "share_of_freehold"):
        add("Lease", "How many years remain on the lease, and has the seller served or received notice to extend it?",
            "Leases under about 80 years usually cost more to extend and can be harder to mortgage.")
        add("Lease", "What are the ground rent and its review terms, and what were the service charges for each of "
                     "the last three years, including the reserve fund balance?",
            "Rising charges and low reserves often lead to large one-off bills.")
        add("Building", "Are any major works planned or Section 20 notices issued, and is there an EWS1 form or "
                        "other confirmation about the external wall materials?",
            "Major works and cladding remediation are common reasons for delayed or failed purchases.")

    if ctx["epc_box"]:
        rating = inp.get("epc_rating")
        add("Energy", ("What works would take the home from EPC " + rating + " to C, have any been quoted, and "
                       "which of the certificate's recommendations have already been done?") if rating else
            "What is the current EPC rating, what works would take it to C, and have any been quoted?",
            "Planned minimum EPC C for rented homes from 1 October 2030 (see the box below).")

    if (ctx["share_newbuild"] or 0) >= NEWBUILD_FLAG:
        add("New-build", "Is this a new-build or recent conversion, and how have resale prices in the development "
                         "compared with the original prices paid?",
            f"About {ctx['share_newbuild']:.0%} of recent sales here were new-builds, which often sell at a premium "
            "that may not hold on resale.")

    cagr, disp_score = ctx["cagr_5y_pct"], ctx["dispersion_score"]
    if cagr is not None and cagr < 0:
        add("Market", "How long has the property been on the market, how many viewings and offers has it had, and has "
                      "the price been reduced?",
            f"£/m² in {ctx['outward']} has changed by {cagr:+.1f}% a year over five years.".replace("-", "−"))
    elif disp_score is not None and disp_score < 25:
        add("Market", "What makes this home different from others nearby that sold for much less or much more per m²?",
            f"Prices per m² in {ctx['outward']} vary more than in three quarters of London.")

    if b["confidence"] == 0:
        add("Evidence", f"Can the agent share recent sold prices for {TYPE_PLURAL[t]} of a similar size within "
                        "walking distance?",
            "Few comparable sales nearby, so page 1 relies on a wider area.")

    crime_score = ctx["percentiles"].get("crime_total_mean", {}).get("score")
    if crime_score is not None and crime_score < 10:
        add("Safety", "What security does the property have (entry system, locks, lighting), and has the seller made "
                      "any insurance claims for break-ins or damage?",
            "Recorded crime in this local area is among the highest 10% of London postcodes.")

    if inp.get("intent") == "let":
        add("Letting", "What rent have similar homes in the building or street achieved recently, and are there "
                       "any restrictions on letting in the lease or title?",
            "Rental demand and lease restrictions decide whether the numbers work for a let.")

    add("Sale", "Why is the seller moving, is there an onward chain, and what timescale are they hoping for?",
        "Chain position and timing often matter as much as price in negotiation.")
    add("Sale", "Have any offers been made or rejected so far, and at what level relative to the asking price?",
        "Tells you how the seller has responded to the market so far.")
    if len(q) < 8:
        add("Costs", "What are the annual council tax band, typical energy bills and any shared or estate charges?",
            "Running costs affect what the home is worth to you.")
    return q[:10]


def compute(store, normalize: Callable[[str], dict], inp: Dict[str, Any]) -> dict:
    pc = normalize(inp["postcode"])
    if pc["kind"] != "full":
        raise OfferPackError("Enter a full unit postcode (for example E15 1AZ) for an Offer Pack.")
    t = inp["property_type"]
    area, asking = float(inp["floor_area"]), float(inp["asking_price"])
    outward = pc["outward"]
    pc_rec = store.get("postcode", pc["compact"])
    out_rec = store.get("outward", outward)
    if not pc_rec and not out_rec:
        raise OfferPackNotFound(f"No sales data for {pc['formatted']} or {outward}.")

    info = store.build_info or {}
    rw = info.get("window_recent_3y") or [None, None]
    window = f"{rw[0]}–{rw[1]}" if rw[0] else "recent sales"
    b = _benchmark(pc_rec, out_rec, t, outward)
    asking_ppsqm = asking / area
    band, band_text = _position(asking_ppsqm, b)
    mid = b["p50"] * area
    rng = {"low": _round_price(b["p25"] * area), "mid": _round_price(mid), "high": _round_price(b["p75"] * area)}

    site = pc_rec or out_rec
    percentiles = {}
    for col, label, src in PERCENTILE_METRICS:
        rec = site if src == "site" else out_rec
        v = _g(rec, col)
        s = store.scorer.metric_score(col, v) if v is not None else None
        percentiles[col] = {"label": label, "value": v, "score": None if s is None else round(s)}

    table = []
    if pc_rec:
        table.append({"basis": f"This postcode, {pc['formatted']}", "p25": _g(pc_rec, f"pp_p25_{t}"),
                      "p50": _g(pc_rec, f"pp_p50_{t}"), "p75": _g(pc_rec, f"pp_p75_{t}"),
                      "n": int(_g(pc_rec, f"n_tx_3y_{t}") or 0)})
    table.append({"basis": "Outward-code fallback" if b["fallback"] else f"Nearby postcodes ({b['n_postcodes']}, weighted)",
                  "p25": b["p25"], "p50": b["p50"], "p75": b["p75"], "n": b["n_sales"],
                  "highlight": True})
    table.append({"basis": f"{outward} outward code", "p25": _g(out_rec, f"pp_p25_{t}"),
                  "p50": _g(out_rec, f"pp_p50_{t}"), "p75": _g(out_rec, f"pp_p75_{t}"),
                  "n": int(_g(out_rec, f"n_tx_3y_{t}") or 0)})
    table.append({"basis": f"{outward}, all property types", "p25": None, "p50": _g(out_rec, "priceper_median_3y"),
                  "p75": None, "n": int(_g(out_rec, "n_tx_3y") or 0)})

    through = info.get("transactions_through")
    last_partial = bool(through) and not through.endswith("12-31")
    series = {
        "flat": trend.get("outward", outward, "flat", TREND_MIN_SALES),
        "house": trend.get("outward", outward, "house", TREND_MIN_SALES),
        "all": trend.get("outward", outward, "all", TREND_MIN_SALES),
        "london": trend.get("london", "LONDON", "all"),
    }
    own = [p for p in series[t] if not (last_partial and p[0] == info.get("year_max"))]
    trend_change = None
    if len(own) >= 2:
        trend_change = {"from_year": own[0][0], "to_year": own[-1][0],
                        "pct": round((own[-1][1] / own[0][1] - 1) * 100, 1)}

    epc_rating = inp.get("epc_rating")
    area_epc = _g(site, "epc_current_eff_mean")
    epc_box = (epc_rating in ("D", "E", "F", "G") or inp.get("intent") == "let"
               or (not epc_rating and area_epc is not None and area_epc < EPC_C_MIN_SCORE))

    fa_ref = _g(pc_rec, f"tfarea_median_{t}") or _g(out_rec, f"tfarea_median_{t}")
    share_nb = _g(pc_rec, "share_newbuild") if pc_rec and (_g(pc_rec, "n_tx_3y") or 0) >= 5 else _g(out_rec, "share_newbuild")

    ctx = {
        "product": PRODUCT_NAME,
        "postcode": pc["formatted"], "outward": outward, "type": t,
        "input": {"floor_area": area, "asking_price": asking, "epc_rating": epc_rating,
                  "tenure": inp.get("tenure"), "intent": inp.get("intent")},
        "benchmark": b,
        "range_gbp": rng,
        "asking_price_per_sqm": round(asking_ppsqm),
        "position": {"band": band, "text": band_text,
                     "gap_gbp": _round_price(asking - mid) if abs(asking - mid) >= 500 else 0,
                     "gap_pct": round((asking_ppsqm / b["p50"] - 1) * 100, 1)},
        "confidence": {"level": b["confidence"], "label": CONF_LABEL[b["confidence"]],
                       "reason": _confidence_reason(b, t, outward, window)},
        "price_per_sqm_table": table,
        "trend": {"series": series, "last_year_partial": last_partial, "through": through,
                  "type_change": trend_change},
        "cagr_5y_pct": _g(out_rec, "cagr_5y_pct"),
        "dispersion_score": percentiles["price_iqr_ratio_3y"]["score"],
        "percentiles": percentiles,
        "share_newbuild": share_nb,
        "floor_area_reference": fa_ref,
        "epc_box": epc_box,
        "area_epc_efficiency": area_epc,
        "windows": {"recent": rw, "cagr_start": info.get("window_cagr_start"), "cagr_end": info.get("window_cagr_end")},
        "data_through": through,
    }
    ctx["alternatives"] = _alternatives(store, out_rec, outward, t, b, area)
    ctx["questions"] = _questions(ctx)
    return ctx


# ---------------------------------------------------------------------------
# PDF helpers (fpdf2, DejaVu Sans for £, m², −, ≥)
# ---------------------------------------------------------------------------
NAVY = (15, 32, 66)
SLATE = (71, 85, 105)
INK = (30, 41, 59)
LIGHT = (241, 245, 249)
RULE = (203, 213, 225)
TEAL = (13, 148, 136)
AMBER = (217, 119, 6)
GREY = (148, 163, 184)
CONF_COLOUR = {2: (21, 128, 61), 1: (202, 138, 4), 0: (185, 28, 28)}


def _fmt(v, kind: str) -> str:
    if v is None:
        return "—"
    if kind == "gbp":
        return f"£{v:,.0f}"
    if kind == "pct":
        return f"{v:+.1f}%".replace("-", "−")
    if kind == "int":
        return f"{v:,.0f}"
    if kind == "1":
        return f"{v:.1f}"
    return str(v)


class _Doc:
    W, M = 210.0, 14.0

    def __init__(self, c: dict, attribution: str):
        from fpdf import FPDF

        self.c, self.attribution = c, attribution
        self.pdf = pdf = FPDF(format="A4", unit="mm")
        pdf.set_auto_page_break(False)
        pdf.add_font("DejaVu", "", str(FONT_REGULAR))
        pdf.add_font("DejaVu", "B", str(FONT_BOLD))
        pdf.set_title(f"{PRODUCT_NAME} - {c['postcode']}")
        pdf.set_creator(APP_TITLE)
        self.cw = self.W - 2 * self.M

    # -- primitives ----------------------------------------------------------
    def font(self, size, bold=False, colour=INK):
        self.pdf.set_font("DejaVu", "B" if bold else "", size)
        self.pdf.set_text_color(*colour)

    def text(self, x, y, w, h, s, size=9, bold=False, colour=INK, align="L"):
        self.font(size, bold, colour)
        self.pdf.set_xy(x, y)
        self.pdf.cell(w, h, s, align=align)

    def para(self, x, y, w, lh, s, size=8.5, bold=False, colour=INK) -> float:
        self.font(size, bold, colour)
        self.pdf.set_xy(x, y)
        self.pdf.multi_cell(w, lh, s, align="L")
        return self.pdf.get_y()

    def page(self, n: int, title: str) -> float:
        c, pdf, M = self.c, self.pdf, self.M
        pdf.add_page()
        pdf.set_fill_color(*NAVY)
        pdf.rect(0, 0, self.W, 22, style="F")
        self.text(M, 6, self.cw, 6, PRODUCT_NAME, 14, True, (255, 255, 255))
        self.text(M, 13.5, self.cw, 5, "Official UK government open data · aggregated sales only", 8, False, (203, 213, 225))
        self.text(M, 6, self.cw, 6, f"{c['postcode']} · {TYPE_SINGULAR[c['type']]}", 11, True, (255, 255, 255), "R")
        self.text(M, 13.5, self.cw, 5, f"Generated {dt.date.today():%d %B %Y}"
                  + (f" · sales through {c['data_through']}" if c.get("data_through") else ""), 8, False,
                  (203, 213, 225), "R")
        self.text(M, 28, self.cw, 8, f"{n}  {title}", 16, True, NAVY)
        pdf.set_draw_color(*RULE)
        pdf.line(M, 287, self.W - M, 287)
        self.text(M, 288.5, self.cw, 4, DISCLAIMER, 6.8, False, SLATE)
        self.text(M, 288.5, self.cw, 4, f"Page {n} of 3", 6.8, False, SLATE, "R")
        return 39.0

    def h2(self, y, s) -> float:
        self.text(self.M, y, self.cw, 6, s, 11.5, True, NAVY)
        return y + 7.5

    # -- page 1 -------------------------------------------------------------
    def page1(self):
        c, pdf, M, cw = self.c, self.pdf, self.M, self.cw
        inp, b, r = c["input"], c["benchmark"], c["range_gbp"]
        y = self.page(1, "Offer range")
        extras = [x for x in (f"EPC {inp['epc_rating']}" if inp.get("epc_rating") else None,
                              (inp.get("tenure") or "").replace("_", " ") or None,
                              {"live": "to live in", "let": "to let"}.get(inp.get("intent") or "")) if x]
        self.text(M, y, cw, 6, f"{TYPE_SINGULAR[c['type']].capitalize()} · {inp['floor_area']:.0f} m² · asking "
                  f"{_fmt(inp['asking_price'], 'gbp')} ({_fmt(c['asking_price_per_sqm'], 'gbp')}/m²)"
                  + ("".join(" · " + e for e in extras)), 10.5, True, INK)
        y += 10

        # Range box
        pdf.set_fill_color(*LIGHT)
        pdf.set_draw_color(*RULE)
        pdf.rect(M, y, cw, 38, style="DF")
        self.text(M + 5, y + 4, cw - 60, 4.5, "Typical price range for this home", 9, True, SLATE)
        self.text(M + 5, y + 12, cw - 60, 12, f"{_fmt(r['low'], 'gbp')} – {_fmt(r['high'], 'gbp')}", 25, True, NAVY)
        src = "outward-code" if b["fallback"] else "nearby"
        self.para(M + 5, y + 26, cw - 62, 3.8,
                  f"Middle of range {_fmt(r['mid'], 'gbp')}. Lower to upper quartile of {src} {TYPE_SINGULAR[c['type']]} "
                  f"£/m² ({_fmt(b['p25'], 'gbp')}–{_fmt(b['p75'], 'gbp')}) × {inp['floor_area']:.0f} m².", 8, False, SLATE)
        conf = c["confidence"]
        bx, bw = M + cw - 52, 47
        pdf.set_fill_color(*CONF_COLOUR[conf["level"]])
        pdf.rect(bx, y + 5, bw, 11, style="F", round_corners=True, corner_radius=2)
        self.text(bx, y + 7.5, bw, 6, f"{conf['label']} confidence", 10.5, True, (255, 255, 255), "C")
        self.text(bx, y + 19, bw, 4, f"{b['n_sales']:,} sales", 9, True, INK, "C")
        self.text(bx, y + 24, bw, 4, "outward-code fallback" if b["fallback"]
                  else f"{b['n_postcodes']} postcodes · ≤{b['radius_m']:,.0f} m", 7.5, False, SLATE, "C")
        y += 45

        # Position bar
        y = self.h2(y, "Where the asking price sits")
        lo = min(b["p25"], c["asking_price_per_sqm"]) * 0.88
        hi = max(b["p75"], c["asking_price_per_sqm"]) * 1.12
        X = lambda v: M + (v - lo) / (hi - lo) * cw  # noqa: E731
        by = y + 9
        pdf.set_fill_color(226, 232, 240)
        pdf.rect(M, by, cw, 7, style="F")
        pdf.set_fill_color(147, 197, 253)
        pdf.rect(X(b["p25"]), by, X(b["p75"]) - X(b["p25"]), 7, style="F")
        pdf.set_draw_color(*NAVY)
        pdf.set_line_width(0.6)
        pdf.line(X(b["p50"]), by - 1, X(b["p50"]), by + 8)
        for v, lab in ((b["p25"], "Lower quartile"), (b["p50"], "Median"), (b["p75"], "Upper quartile")):
            self.text(X(v) - 20, by + 8.5, 40, 3.5, lab, 6.8, False, SLATE, "C")
            self.text(X(v) - 20, by + 12, 40, 3.5, f"{_fmt(v, 'gbp')}/m²", 7.5, True, INK, "C")
        ax = X(c["asking_price_per_sqm"])
        pdf.set_fill_color(*AMBER)
        pdf.set_draw_color(*AMBER)
        pdf.polygon([(ax - 2.2, by - 4.5), (ax + 2.2, by - 4.5), (ax, by - 0.6)], style="F")
        pdf.line(ax, by - 1, ax, by + 7)
        pdf.set_line_width(0.2)
        lx = min(max(ax - 30, M), M + cw - 60)
        self.text(lx, by - 9.5, 60, 4, f"Asking {_fmt(c['asking_price_per_sqm'], 'gbp')}/m²", 8, True, AMBER, "C")
        y = by + 19

        pos, gap = c["position"], c["position"]["gap_gbp"]
        if gap == 0:
            gap_txt = "The asking price is at the middle of the range"
        else:
            gap_txt = (f"The asking price is {_fmt(abs(gap), 'gbp')} ({abs(pos['gap_pct']):.1f}%) "
                       f"{'above' if gap > 0 else 'below'} the middle of the range")
        y = self.para(M, y, cw, 5.2, f"{gap_txt}, {pos['text']}.", 10.5, True, NAVY) + 1.5
        y = self.para(M, y, cw, 4, "Confidence: " + conf["reason"], 8, False, SLATE) + 5

        # £/m² table
        y = self.h2(y, f"Sold £/m², {TYPE_PLURAL[c['type']]}, {c['windows']['recent'][0]}–{c['windows']['recent'][1]}")
        cols = [("Basis", 86, "L"), ("Lower quartile", 26, "R"), ("Median", 24, "R"), ("Upper quartile", 26, "R"),
                ("Sales", 20, "R")]
        pdf.set_draw_color(*RULE)
        self.font(7.5, True, SLATE)
        pdf.set_xy(M, y)
        for name, w, al in cols:
            pdf.cell(w, 6, name, border="B", align=al)
        y += 6
        for row in c["price_per_sqm_table"]:
            pdf.set_xy(M, y)
            if row.get("highlight"):
                pdf.set_fill_color(*LIGHT)
                pdf.rect(M, y, cw, 6.6, style="F")
            vals = [row["basis"], _fmt(row["p25"], "gbp"), _fmt(row["p50"], "gbp"), _fmt(row["p75"], "gbp"),
                    _fmt(row["n"], "int")]
            for (name, w, al), v in zip(cols, vals):
                self.font(8.3, bool(row.get("highlight")), INK)
                pdf.cell(w, 6.6, v, border="B", align=al)
            y += 6.6
        y = self.para(M, y + 1.5, cw, 3.6, "Quartiles are shown only where at least 3 priced sales exist. The highlighted "
                      "row sets the range above; nearby postcodes are weighted by distance (a sale 250 m away counts "
                      "half as much as one in the same postcode). The last row covers all property types.",
                      7, False, SLATE) + 5

        y = self.h2(y, "How to use this page")
        for s in ("The range describes what similar homes nearby sold for per m². It is not a valuation and does not "
                  "reflect condition, floor level, outside space, parking, lease length or the view.",
                  "If the asking price is above the range, the questions on page 3 help you find out why. If it is "
                  "inside the range, the evidence on page 2 shows how the area compares.",
                  "Recheck the floor area: a 10% error in m² moves the range by 10%."):
            y = self.para(M + 4, y, cw - 4, 4.2, "•  " + s, 8.5, False, INK) + 1.2

    # -- page 2 -------------------------------------------------------------
    def chart(self, x, y, w, h):
        c, pdf = self.c, self.pdf
        tr = c["trend"]
        series = [("flat", "Flats " + c["outward"], NAVY, False), ("house", "Houses " + c["outward"], TEAL, False),
                  ("london", "London, all types", GREY, True)]
        pts = {k: tr["series"].get(k) or [] for k, *_ in series}
        allv = [p[1] for v in pts.values() for p in v]
        years = sorted({p[0] for v in pts.values() for p in v})
        if not allv or len(years) < 2:
            self.para(x, y + h / 2, w, 5, "Not enough yearly sales to draw a trend for this outward code.", 9)
            return
        vmin, vmax = min(allv), max(allv)
        pad = (vmax - vmin) * 0.12 or vmax * 0.1
        vmin, vmax = vmin - pad, vmax + pad
        lm, bm, tm = 16, 8, 7
        px, pw, ph = x + lm, w - lm - 2, h - bm - tm
        y += tm
        X = lambda yr: px + (yr - years[0]) / (years[-1] - years[0]) * pw  # noqa: E731
        Y = lambda v: y + ph - (v - vmin) / (vmax - vmin) * ph  # noqa: E731
        pdf.set_draw_color(*RULE)
        pdf.set_line_width(0.15)
        for i in range(5):
            v = vmin + (vmax - vmin) * i / 4
            pdf.line(px, Y(v), px + pw, Y(v))
            self.text(x, Y(v) - 2, lm - 2, 4, f"£{v / 1000:,.1f}k", 6.5, False, SLATE, "R")
        for yr in years:
            lab = f"{yr}*" if tr["last_year_partial"] and yr == years[-1] else str(yr)
            self.text(X(yr) - 8, y + ph + 1.5, 16, 4, lab, 6.8, False, SLATE, "C")
        for key, _label, col, dashed in series:
            p = pts[key]
            if not p:
                continue
            pdf.set_draw_color(*col)
            pdf.set_fill_color(*col)
            pdf.set_line_width(0.7 if key == c["type"] else 0.45)
            if dashed:
                pdf.set_dash_pattern(dash=1.2, gap=1.0)
            for a, bb in zip(p, p[1:]):
                pdf.line(X(a[0]), Y(a[1]), X(bb[0]), Y(bb[1]))
            pdf.set_dash_pattern()
            for yr, v, _n in p:
                pdf.ellipse(X(yr) - 0.8, Y(v) - 0.8, 1.6, 1.6, style="F")
        pdf.set_line_width(0.2)
        lx = px + 2
        for key, label, col, _d in series:
            pdf.set_fill_color(*col)
            pdf.rect(lx, y - tm + 1.2, 4, 1.8, style="F")
            self.text(lx + 5, y - tm, 45, 4, label + (" (this home)" if key == c["type"] else ""), 7, key == c["type"], INK)
            lx += 52

    def page2(self):
        c, pdf, M, cw = self.c, self.pdf, self.M, self.cw
        y = self.page(2, "Market context")
        y = self.h2(y, f"Median sold £/m² by year, {c['outward']}")
        self.chart(M, y, cw, 62)
        y += 66
        notes = []
        tc = c["trend"]["type_change"]
        if tc:
            notes.append(f"{TYPE_PLURAL[c['type']].capitalize()} in {c['outward']}: {_fmt(tc['pct'], 'pct')} from "
                         f"{tc['from_year']} to {tc['to_year']}.")
        if c["cagr_5y_pct"] is not None:
            cs, ce = c["windows"]["cagr_start"] or ["", ""], c["windows"]["cagr_end"] or ["", ""]
            notes.append(f"All types: {_fmt(c['cagr_5y_pct'], 'pct')} a year ({cs[0]}–{cs[1]} vs {ce[0]}–{ce[1]}).")
        if c["trend"]["last_year_partial"]:
            notes.append(f"* sales to {c['trend']['through']} only.")
        notes.append("Years with fewer than 5 sales of a type are not plotted.")
        y = self.para(M, y, cw, 4, " ".join(notes), 7.8, False, SLATE) + 5

        y = self.h2(y, "How this location compares with London")
        self.para(M, y - 1.5, cw, 3.6, "Bar length = share of London postcodes this location does better than "
                  "(50 = typical). Site measures use the unit postcode; market measures use the outward code.",
                  7.3, False, SLATE)
        y += 7
        for col, p in c["percentiles"].items():
            self.text(M, y, 62, 5, p["label"], 8.3, False, INK)
            bx, bw = M + 64, 92
            pdf.set_fill_color(226, 232, 240)
            pdf.rect(bx, y + 1, bw, 3.6, style="F")
            if p["score"] is not None:
                s = p["score"]
                pdf.set_fill_color(*(TEAL if s >= 60 else NAVY if s >= 40 else AMBER))
                pdf.rect(bx, y + 1, bw * s / 100, 3.6, style="F")
            pdf.set_draw_color(*SLATE)
            pdf.line(bx + bw / 2, y + 0.3, bx + bw / 2, y + 5.3)
            self.text(bx + bw + 2, y, 24, 5, "—" if p["score"] is None else f"{p['score']}", 8.5, True, INK, "R")
            y += 6.6
        y += 4

        y = self.h2(y, f"Cheaper areas with similar transport, crime and EPC ({TYPE_PLURAL[c['type']]})")
        alts = c["alternatives"]
        if not alts:
            y = self.para(M, y, cw, 4.2, f"None found: {c['outward']} is already among the cheapest places for "
                          f"{TYPE_PLURAL[c['type']]} with this level of transport access, crime and energy efficiency. "
                          f"No outward code with at least {ALT_MIN_SALES} recent {TYPE_SINGULAR[c['type']]} sales is "
                          f"cheaper per m² while matching PTAL within ±{ALT_PTAL_TOL}, crime within +10% and EPC "
                          f"within −3 points.", 8.5)
        else:
            cols = [("Outward code", 26, "L"), ("Median £/m²", 26, "R"), ("Same size, saving", 34, "R"),
                    ("PTAL", 16, "R"), ("Crime / yr", 22, "R"), ("EPC", 16, "R"), ("Sales", 18, "R"),
                    ("Distance", 24, "R")]
            pdf.set_draw_color(*RULE)
            self.font(7.5, True, SLATE)
            pdf.set_xy(M, y)
            for name, w, al in cols:
                pdf.cell(w, 6, name, border="B", align=al)
            y += 6
            for a in alts:
                pdf.set_xy(M, y)
                vals = [a["outward_code"], _fmt(a["median_price_per_sqm"], "gbp"),
                        f"{_fmt(a['saving_gbp'], 'gbp')} ({abs(a['saving_pct']):.0f}%)", _fmt(a["ptal"], "1"),
                        _fmt(a["crime_per_year"], "int"), _fmt(a["epc_efficiency"], "1"), _fmt(a["sales_3y"], "int"),
                        "—" if a["distance_km"] is None else f"{a['distance_km']:.1f} km"]
                for i, ((name, w, al), v) in enumerate(zip(cols, vals)):
                    self.font(8.3, i in (0, 2), INK)
                    pdf.cell(w, 6.4, v, border="B", align=al)
                y += 6.4
            y = self.para(M, y + 1.5, cw, 3.6,
                          f"Saving = difference in median {TYPE_SINGULAR[c['type']]} £/m² × your floor area, versus the "
                          f"nearby benchmark. Filters vs {c['outward']}: PTAL within ±{ALT_PTAL_TOL}, recorded crime at "
                          f"most 10% higher, mean EPC efficiency at most 3 points lower, ≥{ALT_MIN_SALES} recent sales. "
                          "Distance is between outward-code centres.", 7, False, SLATE)

    # -- page 3 -------------------------------------------------------------
    def page3(self):
        c, pdf, M, cw = self.c, self.pdf, self.M, self.cw
        y = self.page(3, "Questions for the estate agent")
        y = self.para(M, y - 1, cw, 3.8, "Chosen for this home from the figures on pages 1 and 2. Ask for answers in "
                      "writing, and ask your conveyancer to check the legal ones.", 7.8, False, SLATE) + 2.5
        qs = c["questions"][:8] if c["epc_box"] else c["questions"]
        for i, q in enumerate(qs, 1):
            self.text(M, y, 8, 4.5, f"{i}.", 8.8, True, NAVY)
            self.text(M + 8, y, 30, 4, q["topic"].upper(), 6.3, True, TEAL)
            y = self.para(M + 8, y + 3.6, cw - 8, 4.0, q["question"], 8.6, True, INK)
            y = self.para(M + 8, y + 0.2, cw - 8, 3.4, q["why"], 7.2, False, SLATE) + 1.8

        if c["epc_box"]:
            y += 1
            h = 28
            pdf.set_fill_color(254, 243, 199)
            pdf.set_draw_color(*AMBER)
            pdf.rect(M, y, cw, h, style="DF")
            self.text(M + 4, y + 3, cw - 8, 5, "Planned minimum EPC C for rented homes from 1 October 2030", 9.5, True,
                      (120, 53, 15))
            self.para(M + 4, y + 8.5, cw - 8, 3.7,
                      "In January 2026 the government confirmed plans for privately rented homes in England and Wales "
                      "to reach EPC C, or register an exemption, from 1 October 2030, with required landlord spending "
                      "capped at £10,000 per property. The standard is subject to parliamentary approval and will use "
                      "reformed EPC metrics, so today's letter rating may not carry over directly. If you might let "
                      "this home, ask what reaching C would involve and cost before you agree a price.",
                      7.5, False, INK)
            y += h + 4

        y = self.h2(y, "Method and limits")
        rw = c["windows"]["recent"]
        y = self.para(M, y, cw, 3.7,
                      f"Prices are HM Land Registry standard residential sales ({rw[0]}–{rw[1]}), with floor areas from "
                      "linked EPC certificates (postcode × type median where no certificate matched). Flats include "
                      "maisonettes; houses are detached, semi-detached and terraced. The nearby benchmark pools up to "
                      "20 postcodes within 1.5 km that each have at least 3 recent sales of the same type, weighting "
                      "sales by 1 / (1 + (distance / 250 m)²). With fewer than 5 pooled sales it falls back to the "
                      "outward code. Public transport access uses TfL's 2015 PTAL grid, the latest bulk release. "
                      "Crime is annualised data.police.uk recorded crime for the local area (LSOA), excluding "
                      "anti-social behaviour. No individual sale, address or listing appears in this pack.",
                      7.1, False, INK)
        y = max(y + 3, 259)
        pdf.set_draw_color(*RULE)
        pdf.line(M, y, self.W - M, y)
        y = self.para(M, y + 1.5, cw, 4, DISCLAIMER, 8, True, NAVY)
        self.para(M, y + 0.3, cw, 2.8,
                  "Sources: HM Land Registry Price Paid Data; MHCLG Energy Performance of Buildings Data; ONS Postcode "
                  "Directory; English Indices of Deprivation 2025; DEFRA PM2.5; data.police.uk; TfL PTAL 2015 (Open "
                  "Government Licence v2.0). " + self.attribution.replace("(c)", "©"), 5.8, False, SLATE)

    def render(self) -> bytes:
        self.page1()
        self.page2()
        self.page3()
        return bytes(self.pdf.output())


def build_pdf(ctx: dict, attribution: str) -> bytes:
    return _Doc(ctx, attribution).render()
