"""
web.py
Browser web app for the London Property & ESG Risk Checker.

Free (rate limited per IP)
  GET  /app                    Single-page web app (also served at / for browsers, see main.root)
  GET  /web/lookup             Area-level summary for one postcode: outward-code market figures
                               (all property types) + postcode location/ESG figures
  GET  /web/explore            Outward-code explorer rows
  GET  /web/london-map.json    Outline map of London (boroughs + Thames) drawn by the page (see london_map.py)
  GET  /web/explore.csv        CSV download of the explorer rows
  GET  /web/explore-boroughs   Rent mode of "Find an area": one row per borough (ONS average rents +
                               borough means of PTAL, crime and EPC), and /web/explore-boroughs.csv
  POST /web/rent-check         Rent Check: a rent vs ONS recorded rents for the outward code, falling back to
                               the ONS borough average (see rent_check.py)
  POST /web/tenant-pack.pdf    2-page Tenant Check Pack PDF for the same inputs

Paid product (free while PAYWALL_ENABLED=false, the "Free Beta")
  POST /web/offer-pack.pdf     3-page London Offer Pack for one home (see offer_pack.py)
  POST /web/checkout           Start a checkout with the configured payment provider (see payments.py)

Boundary: the free routes never return property-type quartiles, the nearby benchmark, an asking-price
comparison, trend series, alternatives or questions. Those exist only inside the Offer Pack PDF, so
nothing paid is ever sent to the browser in hidden or blurred form.

These routes are NOT on the paid score_router, so the x402 / RapidAPI configuration of
/api/v1/london/score and /api/v1/london/batch is unchanged.
"""
from __future__ import annotations

import csv
import datetime as dt
import html
import io
import math
import os
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Literal, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

import london_map
import offer_pack
import payments
import rent_check

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

APP_TITLE = offer_pack.APP_TITLE
WEB_DISCLAIMER = offer_pack.DISCLAIMER
EXPLORER_MIN_TX = 20

# Browser tab title and link-preview (Open Graph / Twitter Card) text
PAGE_TITLE = "London Property Intelligence — Free Buy & Rent Checker"
PAGE_DESCRIPTION = ("Check London asking prices & rents against official UK Land Registry, ONS, EPC, crime & TfL "
                    "data. Compare 249 areas or 32 boroughs and download a free PDF pack.")
SHARE_IMAGE_PATH = "/static/hero-london.jpg"
SHARE_IMAGE_SIZE = (1920, 1072)          # pixels; checked against the file in tests
SHARE_IMAGE_ALT = "The London skyline"
# Link-preview fetchers usually send "Accept: */*", so "/" recognises them by user agent.
SHARE_BOTS = ("facebookexternalhit", "facebot", "twitterbot", "kakaotalk-scrap", "kakaostory", "redditbot",
              "slackbot", "linkedinbot", "discordbot", "whatsapp", "telegrambot", "skypeuripreview",
              "pinterest", "line-poker", "googlebot", "bingbot")


def wants_html(request: Request) -> bool:
    """Browsers (Accept: text/html) and link-preview / search crawlers get the web app at "/"."""
    if "text/html" in request.headers.get("accept", "").lower():
        return True
    ua = request.headers.get("user-agent", "").lower()
    return any(bot in ua for bot in SHARE_BOTS)


def share_base_url(request: Optional[Request]) -> str:
    """Absolute origin for canonical / og:url / og:image: PUBLIC_BASE_URL, else the host being visited."""
    url = os.getenv("PUBLIC_BASE_URL", "").strip()
    if url.lower().startswith(("https://", "http://")):
        return url.rstrip("/")
    return str(request.base_url).rstrip("/") if request is not None else ""
IMD_N_LSOA = offer_pack.IMD_N_LSOA  # English Indices of Deprivation 2025: number of LSOAs in England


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
    normalize: Optional[Callable[[str], dict]] = None
    rent_fn: Optional[Callable[[dict], dict]] = None
    attribution: str = ""


deps = _Deps()


def configure(store: Any, score_fn: Callable[..., dict], attribution: str,
              normalize: Optional[Callable[[str], dict]] = None,
              rent_fn: Optional[Callable[[dict], dict]] = None) -> None:
    deps.store, deps.score_fn, deps.attribution, deps.normalize = store, score_fn, attribution, normalize
    deps.rent_fn = rent_fn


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
# Free summary (area level only)
# ---------------------------------------------------------------------------
def lookup_summary(postcode: str) -> dict:
    """Area-level summary for the free page.

    Market figures are always the outward code's (all property types); location/ESG figures and the
    composite score come from the same logic as /api/v1/london/score.
    """
    full = deps.score_fn(postcode=postcode, payment_signature=None)
    q, e, s = full["query"], full["esg_and_risk"], full["investment_score"]
    out = deps.store.get("outward", q["outward_code"]) or {}
    imd = e.get("imd")
    info = deps.store.build_info or {}
    return {
        "postcode": q["postcode"],
        "outward_code": q["outward_code"],
        "match_level": q["match_level"],
        "location": _location(q.get("lat"), q.get("long")),
        "location_level": e["source_level"],
        "market_level": "outward",
        "median_price_per_sqm_3y_gbp": _num(out.get("priceper_median_3y"), 0),
        "transactions_3y": int(out.get("n_tx_3y") or 0),
        "cagr_5y_pct": _num(out.get("cagr_5y_pct"), 2),
        "composite_score": s.get("total_score"),
        "grade": s.get("grade"),
        "london_percentile": s.get("london_percentile"),
        "ptal": e.get("ptal"),
        "epc_efficiency": e.get("epc_current_efficiency_mean"),
        "crime_per_year": e.get("crime_total"),
        "imd_rank": None if imd is None else int(round(imd)),
        "imd_decile": imd_decile(imd),
        "pm25_ug_m3": e.get("pm25_ug_m3"),
        # 0-100: share of London postcodes this place does better than (same scale as the Offer Pack bars)
        "london_scores": _london_scores(e, out),
        # rough only: borough 2-bed average rent (ONS) against this area's price for a 70 m² home
        "gross_yield": rent_check.gross_yield(deps.store, q["outward_code"]),
        "windows": {"recent": info.get("window_recent_3y"), "cagr_start": info.get("window_cagr_start"),
                    "cagr_end": info.get("window_cagr_end")},
        "data_through": info.get("transactions_through"),
        "disclaimer": WEB_DISCLAIMER,
    }


def _location(lat, lon) -> Optional[dict]:
    """Where to put the dot on the London map (centre of the postcode or of the outward code)."""
    lat, lon = _num(lat, 5), _num(lon, 5)
    return None if lat is None or lon is None else {"lat": lat, "long": lon}


def _london_scores(e: dict, out: dict) -> dict:
    sc = deps.store.scorer

    def score(col, v):
        r = sc.metric_score(col, v) if v is not None else None
        return None if r is None else round(r)

    price = out.get("priceper_median_3y")
    areas = [r["median_price_per_sqm"] for r in explorer_rows() if r["median_price_per_sqm"] is not None]
    cheaper = (round(100 * sum(1 for x in areas if x > price) / len(areas))
               if price is not None and areas else None)
    return {
        "transport": score("ptal_mean", e.get("ptal")),
        "safety": score("crime_total_mean", e.get("crime_total")),
        "energy": score("epc_current_eff_mean", e.get("epc_current_efficiency_mean")),
        "growth": score("cagr_5y_pct", out.get("cagr_5y_pct")),
        "cheaper_than_pct_of_areas": cheaper,
        "n_areas": len(areas),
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
            "pm25": _num(rec.get("pm25_mean"), 2),   # DEFRA background annual mean, micrograms per m3
            "composite_score": sc.get("total_score"),
            "transactions_3y": int(rec.get("n_tx_3y") or 0),
            "lat": _num(rec.get("lat"), 4),          # centre of the area, for the map
            "long": _num(rec.get("long"), 4),
        })
    rows.sort(key=lambda r: (-(r["composite_score"] or 0), r["outward_code"]))
    _explore_cache.update(scorer_id=id(st.scorer), rows=rows)
    return rows


EXPLORER_COLUMNS = ["outward_code", "median_price_per_sqm", "ptal", "cagr_5y_pct", "epc_efficiency",
                    "crime_per_year", "pm25", "composite_score", "transactions_3y"]
SORT_KEYS = set(EXPLORER_COLUMNS)


def explorer_notes() -> List[str]:
    """Lines printed under a CSV of the area list (the page builds its own CSV from the rows it shows)."""
    return [WEB_DISCLAIMER, deps.attribution]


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
web_router = APIRouter(tags=["Web app"])


DEFAULT_FEEDBACK_URL = ("https://github.com/gianduja317/london-realestate-api/issues/new"
                        "?title=Offer%20Pack%20feedback")


def feedback_url() -> str:
    """Where the 'tell us what was useful' link after a download goes; FEEDBACK_URL=off hides it."""
    url = os.getenv("FEEDBACK_URL", DEFAULT_FEEDBACK_URL).strip()
    if url.lower() in ("", "off", "none", "false"):
        return ""
    return url if url.startswith("https://") else DEFAULT_FEEDBACK_URL


def _rent_ready() -> bool:
    return deps.store is not None and deps.store.loaded and rent_check.rents.loaded


def _n_rent_boroughs() -> str:
    return str(len(rent_check.borough_rows(deps.store)[0])) if _rent_ready() else "the"


def render_app_html(request: Optional[Request] = None) -> str:
    base = share_base_url(request)
    info = (deps.store.build_info if deps.store else None) or {}
    through = info.get("transactions_through")
    month = dt.date.fromisoformat(through).strftime("%b %Y") if through else "2026"
    cfg = payments.public_config()
    subs = {
        "{{PAGE_TITLE}}": html.escape(PAGE_TITLE),
        "{{PAGE_DESCRIPTION}}": html.escape(PAGE_DESCRIPTION),
        "{{CANONICAL_URL}}": html.escape(base + "/"),
        "{{SHARE_IMAGE_URL}}": html.escape(base + SHARE_IMAGE_PATH),
        "{{SHARE_IMAGE_WIDTH}}": str(SHARE_IMAGE_SIZE[0]),
        "{{SHARE_IMAGE_HEIGHT}}": str(SHARE_IMAGE_SIZE[1]),
        "{{SHARE_IMAGE_ALT}}": html.escape(SHARE_IMAGE_ALT),
        "{{DATA_MONTH}}": month,
        "{{N_SALES}}": f"{info.get('n_input_rows', 0):,}",
        "{{N_POSTCODES}}": f"{info.get('n_postcodes', 0):,}",
        "{{EXPLORER_MIN_SALES}}": str(EXPLORER_MIN_TX),
        "{{N_AREAS}}": str(len(explorer_rows())) if deps.store is not None and deps.store.loaded else "London's",
        "{{OFFER_PACK_ARTICLE}}": "an" if cfg["paywall"] else "a free",
        "{{RECENT_FROM_YEAR}}": str((info.get("window_recent_3y") or ["2024"])[0]),
        "{{PAYWALL_ENABLED}}": "true" if cfg["paywall"] else "false",
        "{{PAYMENTS_AVAILABLE}}": "true" if cfg["payments_available"] else "false",
        "{{CHECKOUT_URL}}": (cfg["checkout_url"] or "").replace('"', "%22"),
        "{{FEEDBACK_URL}}": feedback_url().replace('"', "%22"),
        "{{PRODUCT_NAME}}": str(cfg["product"]),
        "{{PRICE_LABEL}}": str(cfg["price_label"]),
        "{{DISCLAIMER}}": WEB_DISCLAIMER,
        "{{N_RENT_BOROUGHS}}": _n_rent_boroughs(),
        "{{RENT_PERIOD}}": rent_check.rents.period_label() if rent_check.rents.loaded else "the latest month",
        "{{LOCAL_RENT_PERIOD}}": rent_check.rents.district_period_label(),
    }
    page = (STATIC_DIR / "app.html").read_text(encoding="utf-8")
    for k, v in subs.items():
        page = page.replace(k, v)
    return page


HERO_IMAGE = STATIC_DIR / "hero-london.jpg"


@web_router.get("/static/hero-london.jpg", include_in_schema=False)
def hero_image() -> FileResponse:
    # only this asset is public: /static is not mounted, so the app.html template itself is never served raw
    return FileResponse(HERO_IMAGE, media_type="image/jpeg",
                        headers={"Cache-Control": "public, max-age=604800"})


@web_router.get("/web/london-map.json", include_in_schema=False)
def web_london_map() -> Response:
    # a static asset: not rate limited, cached by the browser for a day
    if not london_map.maps.loaded:
        raise HTTPException(status_code=404, detail="Map not available.")
    return Response(london_map.maps.body, media_type="application/json",
                    headers={"Cache-Control": "public, max-age=86400"})


@web_router.get("/app", response_class=HTMLResponse, summary="London Property & ESG Risk Checker web app")
def web_app(request: Request):
    return HTMLResponse(render_app_html(request))


@web_router.get("/web/lookup", summary="Web app: free area-level summary for a postcode (rate limited)")
def web_lookup(request: Request, postcode: str = Query(..., max_length=16)):
    rate_limit(request)
    _require_loaded()
    return lookup_summary(postcode)


@web_router.get("/web/explore", summary="Web app: outward-code explorer (rate limited)")
def web_explore(request: Request):
    rate_limit(request)
    _require_loaded()
    rows = explorer_rows()
    return {
        "total_matching": len(rows),
        "rows": rows,
        "min_transactions_3y": EXPLORER_MIN_TX,
        "windows": (deps.store.build_info or {}).get("window_recent_3y"),
        "csv_notes": explorer_notes(),
    }


@web_router.get("/web/explore.csv", summary="Web app: explorer CSV download")
def web_explore_csv(
    request: Request,
    max_price: Optional[float] = None, min_ptal: Optional[float] = None, min_epc: Optional[float] = None,
    max_crime: Optional[float] = None, min_cagr: Optional[float] = None,
    sort: str = "composite_score", order: str = "desc",
):
    rate_limit(request)
    _require_loaded()
    rows = filter_rows(explorer_rows(), max_price, min_ptal, min_epc, max_crime, min_cagr, sort, order)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=EXPLORER_COLUMNS, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    buf.write("\n" + "".join(f"# {line}\n" for line in explorer_notes()))
    return Response(buf.getvalue().encode("utf-8-sig"), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="london_outward_codes_2026.csv"'})


# ---------------------------------------------------------------------------
# London Offer Pack (paid product; free while PAYWALL_ENABLED=false)
# ---------------------------------------------------------------------------
class OfferPackRequest(BaseModel):
    postcode: str = Field(..., max_length=16, description="Full unit postcode, e.g. 'E15 1AZ'")
    property_type: Literal["flat", "house"]
    floor_area: float = Field(..., ge=15, le=2000, description="Internal floor area in m²")
    asking_price: float = Field(..., ge=10_000, le=100_000_000, description="Asking price in £")
    epc_rating: Optional[Literal["A", "B", "C", "D", "E", "F", "G"]] = None
    tenure: Optional[Literal["freehold", "leasehold", "share_of_freehold"]] = None
    intent: Optional[Literal["live", "let"]] = None
    payment_token: Optional[str] = Field(None, max_length=512,
                                         description="Proof of purchase from the payment provider (paywall only)")


def _locked(access: payments.Access) -> JSONResponse:
    cfg = payments.public_config()
    return JSONResponse(status_code=402, content={
        "detail": f"The {cfg['product']} costs {cfg['price_label']}. {access.reason}".strip(),
        "price_label": cfg["price_label"],
        "payments_available": cfg["payments_available"],
        "checkout_url": access.checkout_url,
    })


@web_router.post("/web/offer-pack.pdf", summary="London Offer Pack: 3-page PDF for one home")
def web_offer_pack(request: Request, body: OfferPackRequest):
    rate_limit(request)
    access = payments.access_for(payments.OFFER_PACK, body.payment_token)
    if not access.granted:
        return _locked(access)
    _require_loaded()
    if not offer_pack.trend.loaded:
        raise HTTPException(status_code=503, detail="Offer Pack data not loaded yet. Please retry shortly.")
    try:
        ctx = offer_pack.compute(deps.store, deps.normalize, body.model_dump())
    except offer_pack.OfferPackError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc))
    pdf = offer_pack.build_pdf(ctx, deps.attribution)
    fname = f"london_offer_pack_{ctx['postcode'].replace(' ', '')}.pdf"
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{fname}"',
                             "Cache-Control": "no-store", "X-Access-Mode": access.mode})


def _require_rent_loaded() -> None:
    _require_loaded()
    if not rent_check.rents.loaded:
        raise HTTPException(status_code=503, detail="Rent data not loaded yet. Please retry shortly.")


@web_router.get("/web/explore-boroughs", summary="Web app: borough explorer for renters (rate limited)")
def web_explore_boroughs(request: Request):
    rate_limit(request)
    _require_rent_loaded()
    rows, excluded = rent_check.borough_rows(deps.store)
    meta = rent_check.rents.meta
    return {
        "total": len(rows),
        "rows": rows,
        "excluded": excluded,
        "bedrooms": list(rent_check.BENCH_KEYS),
        "period": meta.get("period"),
        "period_label": rent_check.rents.period_label(),
        "statistic": meta.get("statistic"),
        "source": meta.get("source"),
        "csv_notes": rent_check.borough_notes(deps.attribution),
    }


@web_router.get("/web/explore-boroughs.csv", summary="Web app: borough explorer CSV download")
def web_explore_boroughs_csv(
    request: Request,
    min_ptal: Optional[float] = None, max_crime: Optional[float] = None, min_epc: Optional[float] = None,
    sort: str = "borough_name", order: str = "asc",
):
    rate_limit(request)
    _require_rent_loaded()
    rows = rent_check.filter_borough_rows(rent_check.borough_rows(deps.store)[0], min_ptal, max_crime, min_epc,
                                          sort, order)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=rent_check.BOROUGH_COLUMNS)
    w.writeheader()
    w.writerows(rows)
    buf.write("\n" + "".join(f"# {line}\n" for line in rent_check.borough_notes(deps.attribution)))
    return Response(buf.getvalue().encode("utf-8-sig"), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="london_borough_rents.csv"'})


@web_router.post("/web/rent-check", summary="Web app: free Rent Check (rate limited)")
def web_rent_check(request: Request, body: rent_check.RentCheckRequest):
    rate_limit(request)
    return deps.rent_fn(body.model_dump())


@web_router.post("/web/tenant-pack.pdf", summary="Web app: free 2-page Tenant Check Pack PDF (rate limited)")
def web_tenant_pack(request: Request, body: rent_check.RentCheckRequest):
    rate_limit(request)
    ctx = deps.rent_fn(body.model_dump())
    pdf = rent_check.build_pdf(ctx, deps.attribution)
    fname = f"london_tenant_check_{ctx['postcode'].replace(' ', '')}.pdf"
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{fname}"', "Cache-Control": "no-store"})


class CheckoutRequest(BaseModel):
    product: Literal["offer_pack"] = "offer_pack"


@web_router.post("/web/checkout", summary="Start a checkout with the configured payment provider")
def web_checkout(request: Request, body: CheckoutRequest):
    rate_limit(request)
    if not payments.paywall_enabled():
        return JSONResponse(status_code=409, content={"detail": "Free Beta: no payment needed."})
    provider = payments.get_provider()
    if provider is None:
        return JSONResponse(status_code=503, content={"detail": "Payments are not available yet."})
    return {"checkout_url": provider.create_checkout(body.product, {"product": body.product})}
