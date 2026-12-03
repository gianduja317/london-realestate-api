"""
web.py
Browser web app for the London Property & ESG Risk Checker.

Routes (all free when PAYWALL_ENABLED=false, the default)
  GET  /app                Single-page web app (also served at / for browsers, see main.root)
  GET  /web/lookup         UI summary for one postcode (rate limited)
  GET  /web/explore        Outward-code explorer rows (rate limited; top 5 only when the paywall is on)
  GET  /web/explore.csv    CSV download of the explorer rows (blocked when the paywall is on)
  POST /web/report.pdf     One-page "Market & ESG Risk Snapshot" PDF (blocked when the paywall is on)

These routes are NOT on the paid score_router, so the x402 / RapidAPI configuration of
/api/v1/london/score and /api/v1/london/batch is unchanged. /web/lookup deliberately returns only
the summary fields the UI shows, never the full paid score payload.

PAYWALL_ENABLED=true is enforced server-side (hidden rows are never sent, CSV/PDF return 402).
There is no payment verification yet: with the paywall on, nothing unlocks; STRIPE_CHECKOUT_URL is
only shown as a call to action until a verified Stripe checkout flow is added.
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import math
import os
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
FONT_REGULAR = STATIC_DIR / "fonts" / "DejaVuSans.ttf"
FONT_BOLD = STATIC_DIR / "fonts" / "DejaVuSans-Bold.ttf"

REPORT_TITLE = "London Market & ESG Risk Snapshot"
APP_TITLE = "London Property & ESG Risk Checker"
WEB_DISCLAIMER = "For informational purposes only. Not a formal RICS valuation or financial advice."
EXPLORER_MIN_TX = 20
PAYWALL_PREVIEW_ROWS = 5
IMD_N_LSOA = 33755  # English Indices of Deprivation 2025: number of LSOAs in England


def _flag(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


def paywall_enabled() -> bool:
    return _flag("PAYWALL_ENABLED")


def checkout_url() -> str:
    return os.getenv("STRIPE_CHECKOUT_URL", "").strip()


# ---------------------------------------------------------------------------
# Rate limiting (single Render instance -> in-memory sliding window per client IP)
# ---------------------------------------------------------------------------
class RateLimiter:
    def __init__(self, limit: int, window_s: float = 60.0, max_clients: int = 10_000) -> None:
        self.limit = limit
        self.window = window_s
        self.max_clients = max_clients
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()

    def check(self, key: str) -> Optional[int]:
        """Record a hit; return None if allowed, else seconds until the next slot frees up."""
        now = time.monotonic()
        with self._lock:
            if len(self._hits) > self.max_clients:  # bound memory under a flood of distinct IPs
                stale = [k for k, q in self._hits.items() if not q or now - q[-1] > self.window]
                for k in stale:
                    del self._hits[k]
            q = self._hits[key]
            while q and now - q[0] > self.window:
                q.popleft()
            if len(q) >= self.limit:
                return max(1, int(math.ceil(self.window - (now - q[0]))))
            q.append(now)
            return None


limiter = RateLimiter(int(os.getenv("WEB_RATE_LIMIT_PER_MIN", "20")))


def rate_limit(request: Request) -> None:
    ip = request.client.host if request.client else "unknown"
    retry = limiter.check(ip)
    if retry is not None:
        raise HTTPException(status_code=429, detail="Too many requests. Please wait a minute and try again.",
                            headers={"Retry-After": str(retry)})


# ---------------------------------------------------------------------------
# Dependencies injected by main.py (avoids a circular import)
# ---------------------------------------------------------------------------
class _Deps:
    store: Any = None
    score_fn: Optional[Callable[..., dict]] = None
    attribution: str = ""


deps = _Deps()


def configure(store: Any, score_fn: Callable[..., dict], attribution: str) -> None:
    deps.store, deps.score_fn, deps.attribution = store, score_fn, attribution


def _require_loaded() -> None:
    if deps.store is None or not deps.store.loaded:
        raise HTTPException(status_code=503, detail="Dataset not loaded yet. Please retry shortly.")


def _num(v, nd=1):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), nd)


def imd_decile(rank: Optional[float]) -> Optional[int]:
    if rank is None:
        return None
    return int(min(10, max(1, math.ceil(rank / IMD_N_LSOA * 10))))


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------
def lookup_summary(postcode: str, asking_price: Optional[float], floor_area: Optional[float]) -> dict:
    """Summary fields for the UI and PDF, derived from the same logic as /api/v1/london/score."""
    full = deps.score_fn(postcode=postcode, payment_signature=None)
    q, m, e, s = full["query"], full["market_metrics"], full["esg_and_risk"], full["investment_score"]
    median = m.get("price_per_sqm_median_3y_gbp")
    comparison = None
    if asking_price and floor_area:
        asking_ppsqm = asking_price / floor_area
        comparison = {
            "asking_price_gbp": round(asking_price),
            "floor_area_sqm": round(floor_area, 1),
            "asking_price_per_sqm_gbp": round(asking_ppsqm),
            "area_median_price_per_sqm_gbp": median,
            "diff_pct": round((asking_ppsqm / median - 1) * 100, 1) if median else None,
            "benchmark_price_gbp": round(median * floor_area, -3) if median else None,
        }
    imd = e.get("imd")
    info = deps.store.build_info or {}
    return {
        "postcode": q["postcode"],
        "outward_code": q["outward_code"],
        "match_level": q["match_level"],
        "match_level_description": q["match_level_description"],
        "market_level": m["source_level"],
        "median_price_per_sqm_3y_gbp": median,
        "transactions_3y": m.get("transactions_3y"),
        "cagr_5y_pct": m.get("cagr_5y_pct"),
        "median_floor_area_sqm": m.get("median_floor_area_sqm"),
        "composite_score": s.get("total_score"),
        "grade": s.get("grade"),
        "london_percentile": s.get("london_percentile"),
        "ptal": e.get("ptal"),
        "epc_efficiency": e.get("epc_current_efficiency_mean"),
        "crime_per_year": e.get("crime_total"),
        "imd_rank": None if imd is None else int(round(imd)),
        "imd_decile": imd_decile(imd),
        "pm25_ug_m3": e.get("pm25_ug_m3"),
        "comparison": comparison,
        "windows": {"recent": info.get("window_recent_3y"), "cagr_start": info.get("window_cagr_start"),
                    "cagr_end": info.get("window_cagr_end")},
        "data_through": info.get("transactions_through"),
        "disclaimer": WEB_DISCLAIMER,
    }


_explore_cache: Dict[str, Any] = {"scorer_id": None, "rows": []}


def explorer_rows() -> List[dict]:
    """All outward codes with >= EXPLORER_MIN_TX priced sales in the recent window (cached per load)."""
    st = deps.store
    if _explore_cache["scorer_id"] == id(st.scorer):
        return _explore_cache["rows"]
    rows = []
    for key in st.index.get("outward", {}):
        rec = st.get("outward", key)
        if (rec.get("n_tx_3y") or 0) < EXPLORER_MIN_TX:
            continue
        sc = st.scorer.score(rec)
        rows.append({
            "outward_code": key,
            "median_price_per_sqm": _num(rec.get("priceper_median_3y"), 0),
            "ptal": _num(rec.get("ptal_mean"), 2),
            "cagr_5y_pct": _num(rec.get("cagr_5y_pct"), 2),
            "epc_efficiency": _num(rec.get("epc_current_eff_mean"), 1),
            "crime_per_year": _num(rec.get("crime_total_mean"), 0),
            "composite_score": sc.get("total_score"),
            "transactions_3y": int(rec.get("n_tx_3y") or 0),
        })
    rows.sort(key=lambda r: (-(r["composite_score"] or 0), r["outward_code"]))
    _explore_cache.update(scorer_id=id(st.scorer), rows=rows)
    return rows


SORT_KEYS = {"outward_code", "median_price_per_sqm", "ptal", "cagr_5y_pct", "epc_efficiency",
             "crime_per_year", "composite_score", "transactions_3y"}


def filter_rows(rows: List[dict], max_price, min_ptal, min_epc, max_crime, min_cagr, sort, order) -> List[dict]:
    def ok(r):
        def ge(v, lo):
            return lo is None or (v is not None and v >= lo)

        def le(v, hi):
            return hi is None or (v is not None and v <= hi)

        return (le(r["median_price_per_sqm"], max_price) and ge(r["ptal"], min_ptal)
                and ge(r["epc_efficiency"], min_epc) and le(r["crime_per_year"], max_crime)
                and ge(r["cagr_5y_pct"], min_cagr))

    out = [r for r in rows if ok(r)]
    if sort in SORT_KEYS:
        rev = order != "asc"
        present = [r for r in out if r[sort] is not None]
        missing = [r for r in out if r[sort] is None]
        out = sorted(present, key=lambda r: (r[sort], r["outward_code"]), reverse=rev) + missing
    return out


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
web_router = APIRouter(tags=["Web app (free)"])


def render_app_html() -> str:
    info = (deps.store.build_info if deps.store else None) or {}
    through = info.get("transactions_through")
    month = dt.date.fromisoformat(through).strftime("%b %Y") if through else "2026"
    subs = {
        "{{APP_TITLE}}": APP_TITLE,
        "{{DATA_MONTH}}": month,
        "{{N_SALES}}": f"{info.get('n_input_rows', 0):,}",
        "{{N_POSTCODES}}": f"{info.get('n_postcodes', 0):,}",
        "{{PAYWALL_ENABLED}}": "true" if paywall_enabled() else "false",
        "{{CHECKOUT_URL}}": checkout_url().replace('"', "%22"),
        "{{DISCLAIMER}}": WEB_DISCLAIMER,
        "{{REPORT_TITLE}}": REPORT_TITLE,
    }
    html = (STATIC_DIR / "app.html").read_text(encoding="utf-8")
    for k, v in subs.items():
        html = html.replace(k, v)
    return html


@web_router.get("/app", response_class=HTMLResponse, summary="London Property & ESG Risk Checker web app")
def web_app():
    return HTMLResponse(render_app_html())


@web_router.get("/web/lookup", summary="Web app: postcode summary (rate limited)")
def web_lookup(
    request: Request,
    postcode: str = Query(..., max_length=16),
    asking_price: Optional[float] = Query(None, gt=0, le=1e9),
    floor_area: Optional[float] = Query(None, gt=0, le=10_000),
):
    rate_limit(request)
    _require_loaded()
    return lookup_summary(postcode, asking_price, floor_area)


@web_router.get("/web/explore", summary="Web app: outward-code explorer (rate limited)")
def web_explore(
    request: Request,
    max_price: Optional[float] = None, min_ptal: Optional[float] = None, min_epc: Optional[float] = None,
    max_crime: Optional[float] = None, min_cagr: Optional[float] = None,
    sort: str = "composite_score", order: str = "desc",
):
    rate_limit(request)
    _require_loaded()
    rows = explorer_rows()
    locked = paywall_enabled()
    if locked:
        rows = filter_rows(rows, max_price, min_ptal, min_epc, max_crime, min_cagr, sort, order)
    return {
        "paywall": locked,
        "checkout_url": checkout_url() or None,
        "total_matching": len(rows),
        "rows": rows[:PAYWALL_PREVIEW_ROWS] if locked else rows,
        "min_transactions_3y": EXPLORER_MIN_TX,
        "windows": (deps.store.build_info or {}).get("window_recent_3y"),
    }


def _locked_response(what: str) -> JSONResponse:
    return JSONResponse(status_code=402, content={
        "detail": f"{what} is available with the full report. Unlock to download.",
        "checkout_url": checkout_url() or None,
    })


@web_router.get("/web/explore.csv", summary="Web app: explorer CSV download")
def web_explore_csv(
    request: Request,
    max_price: Optional[float] = None, min_ptal: Optional[float] = None, min_epc: Optional[float] = None,
    max_crime: Optional[float] = None, min_cagr: Optional[float] = None,
    sort: str = "composite_score", order: str = "desc",
):
    rate_limit(request)
    if paywall_enabled():
        return _locked_response("CSV download")
    _require_loaded()
    rows = filter_rows(explorer_rows(), max_price, min_ptal, min_epc, max_crime, min_cagr, sort, order)
    buf = io.StringIO()
    cols = ["outward_code", "median_price_per_sqm", "ptal", "cagr_5y_pct", "epc_efficiency",
            "crime_per_year", "composite_score", "transactions_3y"]
    w = csv.DictWriter(buf, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
    buf.write(f"\n# {WEB_DISCLAIMER}\n# {deps.attribution}\n")
    return Response(buf.getvalue().encode("utf-8-sig"), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="london_outward_codes_2026.csv"'})


class ReportRequest(BaseModel):
    postcode: str = Field(..., max_length=16)
    asking_price: Optional[float] = Field(None, gt=0, le=1e9)
    floor_area: Optional[float] = Field(None, gt=0, le=10_000)
    prepared_by: Optional[str] = Field(None, max_length=80)


@web_router.post("/web/report.pdf", summary="Web app: one-page Market & ESG Risk Snapshot PDF")
def web_report(request: Request, body: ReportRequest):
    rate_limit(request)
    if paywall_enabled():
        return _locked_response("The PDF report")
    _require_loaded()
    summary = lookup_summary(body.postcode, body.asking_price, body.floor_area)
    pdf = build_pdf(summary, (body.prepared_by or "").strip())
    fname = f"london_snapshot_{summary['postcode'].replace(' ', '')}.pdf"
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{fname}"',
                             "Cache-Control": "no-store"})


# ---------------------------------------------------------------------------
# PDF (fpdf2, pure Python; DejaVu Sans for full Unicode: £, m², −, any agency name)
# ---------------------------------------------------------------------------
NAVY = (15, 32, 66)
SLATE = (71, 85, 105)
LIGHT = (241, 245, 249)
RULE = (203, 213, 225)


def _fmt(v, kind: str) -> str:
    if v is None:
        return "—"
    if kind == "gbp":
        return f"£{v:,.0f}"
    if kind == "pct":
        return f"{v:+.2f}%".replace("-", "−")
    if kind == "pct1":
        return f"{v:+.1f}%".replace("-", "−")
    if kind == "int":
        return f"{v:,.0f}"
    if kind == "1":
        return f"{v:.1f}"
    if kind == "2":
        return f"{v:.2f}"
    return str(v)


_FONT_CMAP: Optional[set] = None


def pdf_safe(text: str) -> str:
    """Drop characters DejaVu Sans cannot draw (e.g. CJK, emoji) instead of printing blank glyphs."""
    global _FONT_CMAP
    if _FONT_CMAP is None:
        from fontTools.ttLib import TTFont

        _FONT_CMAP = set(TTFont(str(FONT_BOLD)).getBestCmap()) & set(TTFont(str(FONT_REGULAR)).getBestCmap())
    kept = "".join(ch for ch in text if ord(ch) in _FONT_CMAP or ch == " ")
    return " ".join(kept.split()).strip(" ·-|,/")


def build_pdf(s: dict, prepared_by: str) -> bytes:
    from fpdf import FPDF

    prepared_by = pdf_safe(prepared_by)

    pdf = FPDF(format="A4", unit="mm")
    pdf.set_auto_page_break(False)
    pdf.add_font("DejaVu", "", str(FONT_REGULAR))
    pdf.add_font("DejaVu", "B", str(FONT_BOLD))
    pdf.set_title(f"{REPORT_TITLE} - {s['postcode']}")
    pdf.set_creator(APP_TITLE)
    pdf.add_page()
    W, M = 210, 14
    cw = W - 2 * M

    # Header band
    pdf.set_fill_color(*NAVY)
    pdf.rect(0, 0, W, 30, style="F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_xy(M, 8)
    pdf.set_font("DejaVu", "B", 15)
    pdf.cell(cw, 7, prepared_by or APP_TITLE)
    pdf.set_xy(M, 16)
    pdf.set_font("DejaVu", "", 9)
    pdf.cell(cw, 5, f"Data: {APP_TITLE}" if prepared_by else "Official UK government open data")
    pdf.set_xy(M, 16)
    pdf.cell(cw, 5, f"Generated {dt.date.today():%d %B %Y}" + (f" · Data through {s['data_through']}"
                                                               if s.get("data_through") else ""),
             align="R")

    # Title
    pdf.set_text_color(*NAVY)
    pdf.set_xy(M, 38)
    pdf.set_font("DejaVu", "B", 18)
    pdf.cell(cw, 9, REPORT_TITLE)
    pdf.set_xy(M, 48)
    pdf.set_font("DejaVu", "B", 13)
    pdf.cell(cw, 7, f"{s['postcode']}  ·  outward code {s['outward_code']}")
    pdf.set_xy(M, 56)
    pdf.set_font("DejaVu", "", 8.5)
    pdf.set_text_color(*SLATE)
    pdf.multi_cell(cw, 4.2, f"Basis: {s['match_level_description']}", align="L")

    # Metric cards (2 rows x 4)
    rw = s.get("windows") or {}
    rec = rw.get("recent") or ["", ""]
    cards = [
        (f"Median £/m² ({rec[0]}–{rec[1]})", _fmt(s["median_price_per_sqm_3y_gbp"], "gbp"),
         f"{_fmt(s['transactions_3y'], 'int')} priced sales ({s['market_level']} level)"),
        ("5-year CAGR", _fmt(s["cagr_5y_pct"], "pct"), "median £/m², annualised"),
        ("Composite score", _fmt(s["composite_score"], "1"),
         f"grade {s['grade'] or '—'} · London pct {_fmt(s['london_percentile'], '1')}"),
        ("TfL PTAL", _fmt(s["ptal"], "2"), "0 (worst) – 6.5 (best), 2015 grid"),
        ("EPC efficiency", _fmt(s["epc_efficiency"], "1"), "mean of latest certificates"),
        ("Recorded crime / yr", _fmt(s["crime_per_year"], "int"), "local area (LSOA), excl. ASB"),
        ("IoD2025 deprivation", f"decile {s['imd_decile']}" if s.get("imd_decile") else "—",
         f"rank {_fmt(s['imd_rank'], 'int')} of {IMD_N_LSOA:,} (1 = most deprived)"),
        ("PM2.5", f"{_fmt(s['pm25_ug_m3'], '1')} µg/m³", "DEFRA 2024 background"),
    ]
    gap = 3
    bw = (cw - 3 * gap) / 4
    bh = 27
    y0 = 68
    for i, (label, value, note) in enumerate(cards):
        x = M + (i % 4) * (bw + gap)
        y = y0 + (i // 4) * (bh + gap)
        pdf.set_fill_color(*LIGHT)
        pdf.set_draw_color(*RULE)
        pdf.rect(x, y, bw, bh, style="DF")
        pdf.set_xy(x + 3, y + 3)
        pdf.set_font("DejaVu", "", 7.5)
        pdf.set_text_color(*SLATE)
        pdf.cell(bw - 6, 4, label)
        pdf.set_xy(x + 3, y + 9)
        pdf.set_font("DejaVu", "B", 15)
        pdf.set_text_color(*NAVY)
        pdf.cell(bw - 6, 8, value)
        pdf.set_xy(x + 3, y + 18.5)
        pdf.set_font("DejaVu", "", 6.3)
        pdf.set_text_color(*SLATE)
        pdf.multi_cell(bw - 6, 3, note, align="L")

    # Asking price benchmark
    y = y0 + 2 * (bh + gap) + 6
    pdf.set_xy(M, y)
    pdf.set_font("DejaVu", "B", 12)
    pdf.set_text_color(*NAVY)
    pdf.cell(cw, 7, "Asking price vs. area benchmark")
    y += 9
    pdf.set_xy(M, y)
    pdf.set_font("DejaVu", "", 9.5)
    pdf.set_text_color(30, 41, 59)
    c = s.get("comparison")
    if c and c.get("diff_pct") is not None:
        rows = [
            ("Asking price", _fmt(c["asking_price_gbp"], "gbp")),
            ("Floor area", f"{c['floor_area_sqm']:.1f} m²"),
            ("Asking price per m²", _fmt(c["asking_price_per_sqm_gbp"], "gbp")),
            ("Area median per m²", _fmt(c["area_median_price_per_sqm_gbp"], "gbp")),
            ("Difference vs. area median", _fmt(c["diff_pct"], "pct1")),
            ("Area-median benchmark for this floor area", _fmt(c["benchmark_price_gbp"], "gbp")),
        ]
        for k, v in rows:
            pdf.set_x(M)
            pdf.set_font("DejaVu", "", 9.5)
            pdf.cell(cw * 0.6, 6.2, k, border="B")
            pdf.set_font("DejaVu", "B", 9.5)
            pdf.cell(cw * 0.4, 6.2, v, border="B", align="R", new_x="LMARGIN", new_y="NEXT")
        y = pdf.get_y() + 3
        pdf.set_xy(M, y)
        pdf.set_font("DejaVu", "", 7.5)
        pdf.set_text_color(*SLATE)
        pdf.multi_cell(cw, 3.8, "The benchmark multiplies the floor area by the area's median sold price per m². "
                                "It does not account for condition, layout, floor level, outside space or tenure.",
                       align="L")
    else:
        pdf.multi_cell(cw, 5, "Enter both an asking price and a floor area to compare the asking price with "
                              "the area's median sold price per m².")
    y = pdf.get_y() + 6

    # Method
    pdf.set_xy(M, y)
    pdf.set_font("DejaVu", "B", 12)
    pdf.set_text_color(*NAVY)
    pdf.cell(cw, 7, "How to read this snapshot")
    pdf.set_xy(M, y + 8)
    pdf.set_font("DejaVu", "", 8.3)
    pdf.set_text_color(30, 41, 59)
    cs, ce = rw.get("cagr_start") or ["", ""], rw.get("cagr_end") or ["", ""]
    pdf.multi_cell(cw, 4.3,
                   "Prices are HM Land Registry standard residential sales linked to EPC floor areas. The 5-year "
                   f"CAGR compares the median £/m² of {cs[0]}–{cs[1]} with {ce[0]}–{ce[1]}. The composite score "
                   "(0–100) ranks price stability and growth (30%), public transport access (20%), crime and "
                   "deprivation (20%), air quality (15%) and energy efficiency (15%) against all London postcodes. "
                   "Thinly traded postcodes use outward-code market figures, as stated under Basis.")

    # Footer: disclaimer + OGL attribution
    pdf.set_draw_color(*RULE)
    pdf.line(M, 262, W - M, 262)
    pdf.set_xy(M, 264)
    pdf.set_font("DejaVu", "B", 8.5)
    pdf.set_text_color(*NAVY)
    pdf.multi_cell(cw, 4.2, WEB_DISCLAIMER)
    pdf.set_x(M)
    pdf.set_font("DejaVu", "", 6.4)
    pdf.set_text_color(*SLATE)
    pdf.multi_cell(cw, 3.1,
                   "Sources: HM Land Registry Price Paid Data; MHCLG Energy Performance of Buildings Data; ONS Postcode "
                   "Directory; English Indices of Deprivation 2025; DEFRA PM2.5; data.police.uk; TfL PTAL 2015 "
                   "(Open Government Licence v2.0). " + deps.attribution.replace("(c)", "©"), align="L")
    return bytes(pdf.output())
