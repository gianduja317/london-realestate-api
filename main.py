"""
main.py
London Real Estate & ESG Risk Scoring API (FastAPI)

Endpoints
  Free
    GET /health                     Service and dataset status
    GET /.well-known/agent.json     Agent card (capabilities, pricing, payment terms) for AI agents
    GET /.well-known/agent-card.json  Alias of the agent card
    GET /llms.txt                   LLM-readable service description
  Paid (x402, USDC on Base)
    GET /api/v1/london/score?postcode=E20%201EJ

Architecture
  - health_router / discovery_router : free routers
  - score_router                     : paid router; the x402 payment middleware is
                                       configured only for the routes on this router
  - DataStore                        : loads the Parquet summary once into memory
                                       (numpy arrays + dict index, no pandas)
  - x402                             : official x402 Python SDK (protocol v2), payments are
                                       verified and settled through a facilitator

Run locally
  uvicorn main:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import gc
import hmac
import json
import math
import os
import re
import statistics
import time
from contextlib import asynccontextmanager
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from fastapi import APIRouter, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

import london_map
import offer_pack
import rent_check
import payments
import web
from scoring import SCORING_VERSION, SUBSCORE_LABELS, SUBSCORE_WEIGHTS, Scorer

# ---------------------------------------------------------------------------
# Configuration (environment variables)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = Path(os.getenv("DATA_PATH", BASE_DIR / "data" / "london_summary.parquet"))
TREND_PATH = Path(os.getenv("TREND_PATH", BASE_DIR / "data" / "london_trend.parquet"))
MIN_TX_FOR_POSTCODE = int(os.getenv("MIN_TX_FOR_POSTCODE", "3"))
API_VERSION = "1.1.0"
SERVICE_NAME = "London Real Estate & ESG Risk Scoring API"


def env_flag(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


# --- x402 payment settings ---
ENABLE_X402 = env_flag("ENABLE_X402")
X402_PAY_TO = os.getenv("X402_PAY_TO", "").strip()
X402_NETWORK_NAME = os.getenv("X402_NETWORK", "base-sepolia").strip()
X402_PRICE_ATOMIC = int(os.getenv("X402_PRICE_ATOMIC", "50000"))  # USDC has 6 decimals: 50000 = $0.05
X402_FACILITATOR_URL = os.getenv("X402_FACILITATOR_URL", "https://x402.org/facilitator").strip()
X402_MAX_TIMEOUT_SECONDS = int(os.getenv("X402_MAX_TIMEOUT_SECONDS", "60"))
RAPIDAPI_PROXY_SECRET = os.getenv("RAPIDAPI_PROXY_SECRET", "").strip()

NETWORKS = {
    # name: (CAIP-2 id, USDC contract, display name)
    "base": ("eip155:8453", "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913", "Base Mainnet"),
    "base-sepolia": ("eip155:84532", "0x036CbD53842c5426634e7929541eC2318f3dCF7e", "Base Sepolia (testnet)"),
}
_CAIP_TO_NAME = {v[0]: k for k, v in NETWORKS.items()}
if X402_NETWORK_NAME in _CAIP_TO_NAME:  # accept CAIP-2 ids as well
    X402_NETWORK_NAME = _CAIP_TO_NAME[X402_NETWORK_NAME]
if X402_NETWORK_NAME not in NETWORKS:
    raise RuntimeError(f"X402_NETWORK must be one of {sorted(NETWORKS)} (got '{X402_NETWORK_NAME}')")
X402_NETWORK_CAIP, X402_USDC_ADDRESS, X402_NETWORK_DISPLAY = NETWORKS[X402_NETWORK_NAME]
X402_PRICE_USD = Decimal(X402_PRICE_ATOMIC) / Decimal(10**6)


def public_base_url(request: Optional[Request] = None) -> str:
    """Public base URL: PUBLIC_BASE_URL > RENDER_EXTERNAL_URL (set by Render) > request URL."""
    url = os.getenv("PUBLIC_BASE_URL") or os.getenv("RENDER_EXTERNAL_URL")
    if url:
        return url.rstrip("/")
    if request is not None:
        return str(request.base_url).rstrip("/")
    return "http://127.0.0.1:8000"


# ---------------------------------------------------------------------------
# Postcode normalisation
# ---------------------------------------------------------------------------
FULL_PC_RE = re.compile(r"^[A-Z]{1,2}[0-9][A-Z0-9]?[0-9][A-Z]{2}$")
OUTWARD_RE = re.compile(r"^[A-Z]{1,2}[0-9][A-Z0-9]?$")


def normalize_postcode(raw: str) -> Dict[str, Optional[str]]:
    """'e20 1ej' -> {'compact': 'E201EJ', 'formatted': 'E20 1EJ', 'outward': 'E20', 'kind': 'full'}"""
    compact = re.sub(r"[^A-Z0-9]", "", (raw or "").upper())
    if FULL_PC_RE.match(compact):
        outward = compact[:-3]
        return {"compact": compact, "formatted": f"{outward} {compact[-3:]}",
                "outward": outward, "kind": "full"}
    if OUTWARD_RE.match(compact):
        return {"compact": compact, "formatted": compact, "outward": compact, "kind": "outward"}
    raise HTTPException(
        status_code=422,
        detail=f"Invalid UK postcode format: '{raw}'. Expected a full postcode (e.g. 'E20 1EJ') "
               f"or an outward code (e.g. 'E20').",
    )


# ---------------------------------------------------------------------------
# Data store
# ---------------------------------------------------------------------------
class DataStore:
    def __init__(self) -> None:
        self.loaded = False
        self.error: Optional[str] = None
        self.columns: Dict[str, np.ndarray] = {}
        self.index: Dict[str, Dict[str, int]] = {"postcode": {}, "outward": {}}
        self.scorer: Optional[Scorer] = None
        self.build_info: Dict[str, Any] = {}
        self.load_seconds: Optional[float] = None

    def load(self, path: Path) -> None:
        t0 = time.perf_counter()
        try:
            # Memory-lean load: string columns are kept only as a dict index,
            # numeric columns as float32 numpy arrays.
            pa.set_memory_pool(pa.system_memory_pool())  # return freed memory to the OS promptly
            table = pq.read_table(path, use_threads=False)
            meta = table.schema.metadata or {}
            build_info = json.loads(meta[b"build_info"]) if b"build_info" in meta else {}
            levels = table.column("level").to_pylist()
            keys = table.column("key").to_pylist()
            index: Dict[str, Dict[str, int]] = {"postcode": {}, "outward": {}}
            for i, (lv, k) in enumerate(zip(levels, keys)):
                index.setdefault(lv, {})[k] = i
            pc_mask = np.fromiter((lv == "postcode" for lv in levels), dtype=bool, count=len(levels))
            del levels, keys

            cols: Dict[str, np.ndarray] = {}
            for name in table.column_names:
                if name in ("level", "key", "outward"):
                    continue
                # numeric columns: null -> NaN
                cols[name] = table.column(name).to_numpy(zero_copy_only=False).astype("float32")
            del table
            gc.collect()
            pa.default_memory_pool().release_unused()
            self.columns = cols
            self.index = index

            self.scorer = Scorer({k: v[pc_mask] for k, v in cols.items()})
            gc.collect()

            self.build_info = build_info  # embedded in the Parquet schema metadata by the build script
            self.loaded = True
            self.error = None
        except Exception as exc:  # keep the server up and report the cause on /health
            self.loaded = False
            self.error = f"{type(exc).__name__}: {exc}"
        self.load_seconds = round(time.perf_counter() - t0, 2)

    def get(self, level: str, key: str) -> Optional[Dict[str, Any]]:
        i = self.index.get(level, {}).get(key)
        if i is None:
            return None
        out = {}
        for k, arr in self.columns.items():
            v = arr[i]
            if isinstance(v, (float, np.floating)):
                v = None if math.isnan(v) else float(v)
            out[k] = v
        return out


store = DataStore()


# ---------------------------------------------------------------------------
# Static metadata shared by responses and discovery documents
# ---------------------------------------------------------------------------
OGL_V3_URL = "https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/"
DATA_SOURCES = [
    "HM Land Registry Price Paid Data 2019-2026 (Open Government Licence v3.0)",
    "Energy Performance of Buildings Data: domestic EPC certificates (MHCLG, Open Government Licence v3.0)",
    "ONS Postcode Directory, November 2026 (Office for National Statistics, Open Government Licence v3.0)",
    "English Indices of Deprivation 2025 (MHCLG, Open Government Licence v3.0)",
    "Background annual mean PM2.5 2024, Pollution Climate Mapping (DEFRA UK-AIR, Open Government Licence v3.0)",
    "Street-level recorded crime (Metropolitan Police Service and City of London Police via data.police.uk, "
    "Open Government Licence v3.0)",
    "Public Transport Accessibility Levels 2015 (Transport for London via London Datastore, "
    "Open Government Licence v2.0)",
]
ATTRIBUTION = (
    "Contains HM Land Registry data (c) Crown copyright and database right 2026. This data is licensed under "
    "the Open Government Licence v3.0. "
    "Contains public sector information licensed under the Open Government Licence v3.0 "
    f"({OGL_V3_URL}). "
    "Contains OS data (c) Crown copyright and database right 2026. "
    "Contains Royal Mail data (c) Royal Mail copyright and database right 2026. "
    "Contains National Statistics data (c) Crown copyright and database right 2026. "
    "PTAL data (c) Transport for London, licensed under the Open Government Licence v2.0."
)
DISCLAIMER = (
    "Statistical indicators derived from public datasets, provided for research and screening "
    "purposes only. This is not investment, legal or tax advice, nor a formal valuation. "
    "Past price performance is not indicative of future results."
)
SCORE_PATH = "/api/v1/london/score"
BATCH_PATH = "/api/v1/london/batch"
BATCH_PRICE_ATOMIC = 1_000_000  # $1.00 USDC per batch
EXAMPLE_POSTCODE = "E20 1EJ"


def pricing_info(price_atomic: Optional[int] = None) -> dict:
    atomic = X402_PRICE_ATOMIC if price_atomic is None else price_atomic
    price_usd = Decimal(atomic) / Decimal(10**6)
    return {
        "enabled": ENABLE_X402,
        "protocol": "x402",
        "protocol_version": 2,
        "scheme": "exact",
        "network": X402_NETWORK_NAME,
        "network_caip2": X402_NETWORK_CAIP,
        "network_display": X402_NETWORK_DISPLAY,
        "asset": "USDC",
        "asset_address": X402_USDC_ADDRESS,
        "asset_decimals": 6,
        "price_atomic": str(atomic),
        "price_usd": f"{price_usd:f}",
        "pay_to": X402_PAY_TO or None,
        "facilitator": None if not ENABLE_X402 else X402_FACILITATOR_URL_EFFECTIVE,
        "payment_header": "PAYMENT-SIGNATURE (x402 v2)",
        "settlement_header": "PAYMENT-RESPONSE",
        "charged_only_on_success": True,
    }


# ---------------------------------------------------------------------------
# Router: free (health)
# ---------------------------------------------------------------------------
health_router = APIRouter(tags=["Free"])


@health_router.get("/health", summary="Service and dataset health check (free)")
def health():
    size_mb = round(DATA_PATH.stat().st_size / 1024**2, 2) if DATA_PATH.exists() else None
    return {
        "status": "ok" if store.loaded else "degraded",
        "commit": os.getenv("RENDER_GIT_COMMIT", "local")[:7],
        "api_version": API_VERSION,
        "scoring_version": SCORING_VERSION,
        "payments": {
            "x402_enabled": ENABLE_X402,
            "network": X402_NETWORK_NAME,
            "price_usd": f"{X402_PRICE_USD:f}",
        },
        "database": {
            "loaded": store.loaded,
            "error": store.error,
            "path": DATA_PATH.name,
            "size_mb": size_mb,
            "n_postcodes": len(store.index.get("postcode", {})),
            "n_outward_codes": len(store.index.get("outward", {})),
            "load_seconds": store.load_seconds,
            "build_info": store.build_info or None,
        },
        "offer_pack": {
            "trend_loaded": offer_pack.trend.loaded,
            "trend_error": offer_pack.trend.error,
            "paywall_enabled": payments.paywall_enabled(),
            "payment_provider": payments.provider_name(),
        },
        "rent_check": rent_check.rents.health(),
        "london_map": london_map.maps.health(),
    }


# ---------------------------------------------------------------------------
# Router: paid (x402)
# ---------------------------------------------------------------------------
score_router = APIRouter(prefix="/api/v1/london", tags=["Paid (x402)"])


def _r(v, nd=1):
    return None if v is None else round(v, nd)


def _market(rec: Dict[str, Any], level: str) -> dict:
    return {
        "source_level": level,
        "price_per_sqm_mean_3y_gbp": _r(rec.get("priceper_mean_3y"), 0),
        "price_per_sqm_median_3y_gbp": _r(rec.get("priceper_median_3y"), 0),
        "cagr_5y_pct": _r(rec.get("cagr_5y_pct"), 2),
        "price_dispersion_iqr_ratio_3y": _r(rec.get("price_iqr_ratio_3y"), 3),
        "transactions_3y": int(rec["n_tx_3y"]) if rec.get("n_tx_3y") is not None else 0,
        "transactions_total": int(rec["n_tx_total"]) if rec.get("n_tx_total") is not None else 0,
        "median_floor_area_sqm": _r(rec.get("tfarea_median"), 1),
        "share_flats": _r(rec.get("share_flat"), 3),
        "share_freehold": _r(rec.get("share_freehold"), 3),
    }


def _esg(rec: Dict[str, Any], level: str) -> dict:
    return {
        "source_level": level,
        "epc_current_efficiency_mean": _r(rec.get("epc_current_eff_mean"), 1),
        "epc_potential_rating_ab_share": _r(rec.get("epc_potential_ab_share"), 3),
        "pm25_ug_m3": _r(rec.get("pm25_mean"), 2),
        "crime_total": _r(rec.get("crime_total_mean"), 1),
        "burglary": _r(rec.get("burglary_mean"), 1),
        "ptal": _r(rec.get("ptal_mean"), 2),
        "imd": _r(rec.get("imd"), 2),
    }


MARKET_COLS = ("priceper_mean_3y", "priceper_median_3y", "cagr_5y_pct", "price_iqr_ratio_3y",
               "n_tx_3y", "n_tx_total", "tfarea_median", "share_flat", "share_freehold")

MATCH_LEVEL_DOC = {
    "postcode": "Unit postcode found with sufficient recent transactions; all metrics at postcode level.",
    "postcode_with_outward_fallback": "Unit postcode found but with fewer than the minimum recent "
                                      "transactions; market metrics use the outward code, location/ESG "
                                      "metrics use the unit postcode.",
    "outward_fallback": "Unit postcode not in the dataset; all metrics use the outward code.",
    "outward": "An outward code was queried; all metrics at outward-code level.",
}


@score_router.get(
    "/score",
    summary="Investment & ESG risk score for a London postcode (paid via x402)",
    description=(
        "Returns transaction-based market metrics, location and ESG risk indicators, and a "
        "deterministic 0-100 composite investment score with sub-scores and a London-wide "
        "percentile. Accepts a full unit postcode (e.g. `E20 1EJ`) or an outward code (e.g. `E20`); "
        "spacing and case are normalised. When x402 is enabled, the request must carry a valid "
        "x402 payment (`PAYMENT-SIGNATURE` header); unpaid requests receive HTTP 402 with payment "
        "requirements. Payment is settled only when the response is successful."
    ),
)
def london_score(
    postcode: str = Query(..., description="UK postcode, e.g. 'E20 1EJ' or outward code 'E20'",
                          examples=[EXAMPLE_POSTCODE]),
    payment_signature: Optional[str] = Header(
        None, alias="PAYMENT-SIGNATURE",
        description="x402 v2 payment payload (base64). Required when x402 is enabled."),
):
    if not store.loaded:
        raise HTTPException(status_code=503, detail=f"Dataset not loaded: {store.error}")

    pc = normalize_postcode(postcode)
    pc_rec = store.get("postcode", pc["compact"]) if pc["kind"] == "full" else None
    out_rec = store.get("outward", pc["outward"])

    # ---- determine match level ----
    if pc["kind"] == "outward":
        match_level = "outward"
    elif pc_rec and (pc_rec.get("n_tx_3y") or 0) >= MIN_TX_FOR_POSTCODE:
        match_level = "postcode"
    elif pc_rec and out_rec:
        match_level = "postcode_with_outward_fallback"
    elif out_rec:
        match_level = "outward_fallback"
    elif pc_rec:
        match_level = "postcode"  # no outward record: use the thin postcode sample
    else:
        # 404 is not settled by the x402 middleware, so the caller is not charged
        raise HTTPException(status_code=404,
                            detail=f"No data for '{pc['formatted']}' or outward code '{pc['outward']}'.")

    # Market metrics: postcode if sufficiently traded, otherwise outward code
    market_src, market_level = ((pc_rec, "postcode") if match_level == "postcode"
                                else (out_rec, "outward"))
    # Location/ESG metrics are site attributes: prefer the unit postcode when available
    esg_src, esg_level = (pc_rec, "postcode") if pc_rec else (out_rec, "outward")
    loc_src = pc_rec or out_rec

    merged = dict(esg_src)
    for c in MARKET_COLS:
        merged[c] = market_src.get(c)
    # If postcode-level CAGR/dispersion is missing (thin sample), borrow outward values for scoring only
    imputed: List[str] = []
    if market_level == "postcode" and out_rec:
        for c in ("cagr_5y_pct", "price_iqr_ratio_3y"):
            if merged.get(c) is None and out_rec.get(c) is not None:
                merged[c] = out_rec[c]
                imputed.append(c)
    score = store.scorer.score(merged)
    score["imputed_from_outward"] = imputed

    response = {
        "query": {
            "input": postcode,
            "postcode": pc["formatted"],
            "outward_code": pc["outward"],
            "match_level": match_level,
            "match_level_description": MATCH_LEVEL_DOC[match_level],
            "lat": _r(loc_src.get("lat"), 6),
            "long": _r(loc_src.get("long"), 6),
        },
        "market_metrics": _market(market_src, market_level),
        "esg_and_risk": _esg(esg_src, esg_level),
        "investment_score": score,
        "metadata": {
            "data_sources": DATA_SOURCES,
            "attribution": ATTRIBUTION,
            "methodology": {
                "recent_window_years": store.build_info.get("window_recent_3y"),
                "cagr_windows": {
                    "start": store.build_info.get("window_cagr_start"),
                    "end": store.build_info.get("window_cagr_end"),
                    "definition": "Five-year compound annual growth rate of the median price per "
                                  "square metre, end window vs. start window.",
                },
                "price_dispersion_definition": "Interquartile range of price per square metre over "
                                               "the recent window divided by its median.",
                "esg_definitions": {
                    "pm25": "DEFRA PCM 2024 background annual mean PM2.5 at the nearest 1 km grid cell.",
                    "crime": "Annualised street-level recorded crimes (excluding anti-social behaviour) in "
                             "the postcode's LSOA over the latest 36 months published by data.police.uk.",
                    "ptal": "TfL 2015 PTAL at the nearest 100 m grid point.",
                    "imd": "English Indices of Deprivation 2025 IMD rank of the LSOA (1 = most deprived).",
                    "epc": "Mean current energy efficiency of the latest EPC certificate per property.",
                    "outward_level": "Transaction-weighted mean of the postcode values.",
                },
                "postcode_min_transactions": MIN_TX_FOR_POSTCODE,
                "scoring": store.scorer.describe(),
            },
            "data_build": {k: store.build_info.get(k)
                           for k in ("built_at", "year_min", "year_max", "transactions_through")},
            "units": {"price": "GBP per square metre", "pm25": "micrograms per cubic metre",
                      "crime": "recorded crimes per year in the LSOA", "ptal": "0 (worst) - 6.5 (best)",
                      "imd": "IMD 2025 rank, 1 (most deprived) - 33755 (least deprived)"},
            "api_version": API_VERSION,
            "disclaimer": DISCLAIMER,
        },
    }
    if match_level == "postcode_with_outward_fallback":
        response["postcode_level_raw"] = {
            "note": f"Fewer than {MIN_TX_FOR_POSTCODE} transactions at this unit postcode in the recent "
                    f"window; market metrics above are reported at outward-code level. The thin "
                    f"postcode-level sample is shown here for reference.",
            "market_metrics": _market(pc_rec, "postcode"),
        }
    return response


class BatchScoreRequest(BaseModel):
    postcodes: List[str] = Field(..., min_length=1, max_length=500,
                                 description="Between 1 and 500 UK postcodes or outward codes.")


@score_router.post(
    "/batch",
    summary="Score a portfolio of 1-500 London postcodes (paid via x402 or RapidAPI)",
    description=(
        "Scores each postcode independently. Invalid or missing postcodes are returned as per-item "
        "errors, so a partial batch still succeeds. x402 price: $1.00 USDC per request."
    ),
)
def london_batch_score(request: BatchScoreRequest):
    if not store.loaded:
        raise HTTPException(status_code=503, detail=f"Dataset not loaded: {store.error}")

    results = []
    successful_scores = []
    not_found = 0
    for raw in request.postcodes:
        try:
            result = london_score(postcode=raw, payment_signature=None)
            results.append(result)
            score = result["investment_score"].get("total_score")
            if score is not None:
                successful_scores.append(float(score))
        except HTTPException as exc:
            not_found += 1
            results.append({"input": raw, "error": exc.detail})

    return {
        "summary": {
            "requested": len(request.postcodes),
            "scored": len(request.postcodes) - not_found,
            "not_found": not_found,
            "mean_score": round(statistics.mean(successful_scores), 1) if successful_scores else None,
            "median_score": round(statistics.median(successful_scores), 1) if successful_scores else None,
        },
        "results": results,
    }


# ---------------------------------------------------------------------------
# Router: paid (x402) - London Rent Check
# ---------------------------------------------------------------------------
RENT_CHECK_PATH = "/api/v1/rent-check"
rent_router = APIRouter(tags=["Paid (x402)"])


def run_rent_check(inp: dict) -> dict:
    """Shared by the paid API route and the free web routes (web.py)."""
    if not store.loaded:
        raise HTTPException(status_code=503, detail=f"Dataset not loaded: {store.error}")
    if not rent_check.rents.loaded:
        raise HTTPException(status_code=503, detail=f"Rent data not loaded: {rent_check.rents.error}")
    try:
        return rent_check.compute(store, normalize_postcode, inp)
    except rent_check.RentCheckError as exc:  # 404 / 422 are not settled by x402, so the caller is not charged
        raise HTTPException(status_code=exc.status_code, detail=str(exc))


@rent_router.post(
    RENT_CHECK_PATH,
    summary="Compare a London rent with official ONS local rents or the borough average (paid via x402 or RapidAPI)",
    description=(
        "For a London postcode, a rent (per month or per week) and a rent type (room, studio, 1 to 4+ bed), "
        "returns a verdict plus area context (EPC, recorded crime, PTAL), up to three nearby boroughs with a "
        "lower average, and a renters' rights checklist for England. `benchmark.level` says what the rent was "
        "compared with: `outward` = rents ONS recorded for that outward code over 12 months (median, and the "
        "25th to 75th percentile range when published; `benchmark.method` is `quartile_range` or `median`), or "
        "`borough` = the ONS Price Index of Private Rents borough average (1 to 4+ bed only) when the local "
        "sample is too small. The two ONS series are not comparable and are never mixed or adjusted. For a "
        "room up to 30% above the recorded range, `benchmark.advert_allowance` is true and `verdict_tone` is "
        "`neutral`, because room adverts usually include bills and sit above recorded rents. When "
        "neither has a like-for-like figure (for example a room with no local sample) `benchmark.available` "
        "is false and the rest of the response is still returned. Requires an x402 payment when x402 is "
        "enabled; free otherwise."
    ),
)
def rent_check_api(body: rent_check.RentCheckRequest):
    return run_rent_check(body.model_dump())


PAID_PATHS = [route.path for route in score_router.routes] + [RENT_CHECK_PATH]


# ---------------------------------------------------------------------------
# Router: free (AI agent discovery)
# ---------------------------------------------------------------------------
discovery_router = APIRouter(tags=["Free"])


@discovery_router.get("/api/v1/london/sample", summary="Free property and ESG sample for E20 1EJ")
def london_sample():
    """Return a live score response for the fixed sample postcode without payment."""
    return london_score(EXAMPLE_POSTCODE)

INPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "postcode": {
            "type": "string",
            "description": "UK postcode (full unit postcode such as 'E20 1EJ' or outward code such as 'E20'). "
                           "Case and spacing are normalised.",
        }
    },
    "required": ["postcode"],
}
OUTPUT_EXAMPLE = {
    "query": {"postcode": "E20 1EJ", "outward_code": "E20", "match_level": "postcode", "lat": 51.54, "long": -0.01},
    "market_metrics": {"price_per_sqm_median_3y_gbp": 9500, "cagr_5y_pct": 1.8, "transactions_3y": 42},
    "esg_and_risk": {"epc_current_efficiency_mean": 78.0, "pm25_ug_m3": 9.6, "crime_total": 120.0, "ptal": 5.1, "imd": 22.4},
    "investment_score": {"total_score": 71.5, "grade": "B", "london_percentile": 82.3},
}


@discovery_router.get("/.well-known/agent.json", summary="Agent card for AI agent discovery (free)")
@discovery_router.get("/.well-known/agent-card.json", include_in_schema=False)
def agent_card(request: Request):
    base = public_base_url(request)
    return {
        "name": SERVICE_NAME,
        "description": (
            "Pay-per-call London residential property intelligence. For any London postcode, returns "
            "transaction-based price metrics (GBP per sqm, five-year CAGR, volumes), location and ESG "
            "risk indicators (EPC energy efficiency, PM2.5, crime, PTAL transport access, deprivation) "
            "and a deterministic 0-100 investment score with sub-scores and a London-wide percentile. "
            "Built on official UK government open data (HM Land Registry, MHCLG EPC, ONS, DEFRA, TfL, "
            "police.uk) under the Open Government Licence v3.0."
        ),
        "url": base,
        "version": API_VERSION,
        "provider": {"organization": os.getenv("PROVIDER_NAME", "London Real Estate Scoring API"),
                     "url": os.getenv("PROVIDER_URL", base)},
        "documentationUrl": f"{base}/docs",
        "capabilities": {"streaming": False, "pushNotifications": False},
        "authentication": {"schemes": (
            (["x402"] if ENABLE_X402 else [])
            + (["X-RapidAPI-Proxy-Secret"] if RAPIDAPI_PROXY_SECRET else [])
        ) or ["none"]},
        "defaultInputModes": ["application/json"],
        "defaultOutputModes": ["application/json"],
        "skills": [{
            "id": "london-postcode-score",
            "name": "London postcode investment & ESG risk score",
            "description": "Score a London postcode on price stability, transport access, crime and "
                           "deprivation risk, air quality and energy efficiency (0-100).",
            "tags": ["real-estate", "london", "property", "esg", "risk-scoring", "uk-open-data"],
            "examples": [f"Score the London postcode {EXAMPLE_POSTCODE}",
                         "What is the investment and ESG risk profile of E14?"],
            "inputModes": ["application/json"],
            "outputModes": ["application/json"],
        }, {
            "id": "london-portfolio-batch-score",
            "name": "London portfolio postcode batch score",
            "description": "Score 1-500 postcodes in one request; returns per-item errors and portfolio summary statistics.",
            "tags": ["real-estate", "portfolio", "batch", "london", "esg", "risk-scoring"],
            "examples": ["Score the London portfolio E20 1EJ, SW1A 1AA and EC1A 1BB"],
            "inputModes": ["application/json"],
            "outputModes": ["application/json"],
        }, {
            "id": "london-rent-check",
            "name": "London rent check",
            "description": "Compare a monthly or weekly rent with ONS recorded rents for that outward code and "
                           "rent type (median and quartile range), falling back to the ONS borough average; "
                           "returns nearby cheaper boroughs, area context and a renters' rights checklist.",
            "tags": ["real-estate", "london", "rent", "tenants", "uk-open-data"],
            "examples": ["Is £1,900 a month fair for a 2-bed in E15 1AZ?"],
            "inputModes": ["application/json"],
            "outputModes": ["application/json"],
        }],
        "endpoints": [{
            "method": "GET",
            "url": f"{base}{SCORE_PATH}",
            "example": f"{base}{SCORE_PATH}?postcode=E20%201EJ",
            "input_schema": INPUT_SCHEMA,
            "output_example": OUTPUT_EXAMPLE,
            "pricing": pricing_info(),
        }, {
            "method": "POST",
            "url": f"{base}{BATCH_PATH}",
            "input_schema": {"type": "object", "properties": {
                "postcodes": {"type": "array", "items": {"type": "string"},
                              "minItems": 1, "maxItems": 500}}, "required": ["postcodes"]},
            "pricing": pricing_info(BATCH_PRICE_ATOMIC),
        }, {
            "method": "POST",
            "url": f"{base}{RENT_CHECK_PATH}",
            "example": {"postcode": "E15 1AZ", "rent": 1900, "rent_period": "pcm", "bedroom_type": "2"},
            "input_schema": rent_check.RentCheckRequest.model_json_schema(),
            "pricing": pricing_info(),
        }],
        "free_endpoints": [f"{base}/api/v1/london/sample", f"{base}/health", f"{base}/llms.txt", f"{base}/openapi.json",
                           f"{base}/app"],
        "rankings_report": "https://github.com/gianduja317/london-realestate-api/blob/main/LONDON_BOROUGH_RANKINGS.md",
        "openapi": f"{base}/openapi.json",
        "data_licence": f"Open Government Licence v3.0 ({OGL_V3_URL}); PTAL 2015 under OGL v2.0",
        "attribution": ATTRIBUTION,
        "disclaimer": DISCLAIMER,
    }


@discovery_router.get("/llms.txt", response_class=PlainTextResponse,
                      summary="LLM-readable service description (free)")
def llms_txt(request: Request):
    base = public_base_url(request)
    pay = (f"x402 v2, scheme `exact`, {X402_PRICE_USD:f} USDC per successful call on "
           f"{X402_NETWORK_DISPLAY} ({X402_NETWORK_CAIP}), USDC contract `{X402_USDC_ADDRESS}`."
           if ENABLE_X402 else "Payments are currently disabled; the endpoint is free to call.")
    weights = "\n".join(f"- {SUBSCORE_LABELS[k]}: {int(w * 100)}%" for k, w in SUBSCORE_WEIGHTS.items())
    return f"""# {SERVICE_NAME}

> Pay-per-call London residential property intelligence for AI agents. One GET request returns
> transaction-based price metrics, location and ESG risk indicators, and a deterministic 0-100
> investment score for any London postcode, built on UK Government open data.

## Paid endpoints

- [Postcode score]({base}{SCORE_PATH}?postcode=E20%201EJ): `GET {SCORE_PATH}?postcode=<UK postcode>`
  - Input: `postcode`, a full unit postcode (`E20 1EJ`) or an outward code (`E20`); case and spacing are normalised.
  - Output: JSON with `query`, `market_metrics`, `esg_and_risk`, `investment_score`, `metadata`.
  - `query.match_level` is one of `postcode`, `postcode_with_outward_fallback`, `outward_fallback`, `outward`.
  - Errors: 422 invalid postcode, 404 no data (not charged), 402 payment required.

- [Portfolio batch score]({base}{BATCH_PATH}): `POST {BATCH_PATH}` with JSON `{{"postcodes":[...]}}`
  - Accepts 1-500 postcode/outward-code strings. Invalid or missing entries are returned as item errors.
  - x402 price: $1.00 USDC per request; a valid RapidAPI proxy secret can also authorize the request.
  - Summary includes requested, scored, not_found, mean_score and median_score.

- [Rent check]({base}{RENT_CHECK_PATH}): `POST {RENT_CHECK_PATH}` with JSON
  `{{"postcode":"E15 1AZ","rent":1900,"rent_period":"pcm","bedroom_type":"2"}}`
  - `rent_period` is `pcm` (default) or `pw` (weekly, converted with x 52 / 12); `bedroom_type` is one of
    `room`, `studio`, `1`, `2`, `3`, `4plus`.
  - Output: `borough`, `benchmark` (level, method, median / quartiles or borough average, difference,
    verdict, notes), `context` (EPC, crime, PTAL), `cheaper_boroughs` (up to 3 within 10 km), `deposit`,
    `checklist`, `warnings`, `source`, `borough_source`.
  - `benchmark.level` is `outward` (rents ONS recorded for that outward code and rent type: verdict from the
    25th to 75th percentile range, or from the median when no range is published) or `borough` (ONS borough
    average for 1 to 4+ bedrooms, used when the local sample is too small). When neither has a like-for-like
    figure (for example a room with no local sample, or the City of London) `benchmark.available` is false;
    nothing errors. Figures are unadjusted recorded rents; current asking rents may be higher.
  - Local rents: {rent_check.rents.district_meta.get("source")}, {rent_check.rents.district_period_label()}.
    Borough averages: {rent_check.rents.meta.get("source")}, {rent_check.rents.meta.get("period")}.
    Both Open Government Licence v3.0; the two series are not comparable with each other.
  - Same x402 price as the postcode score. Errors: 422 invalid input, 404 not a London postcode (not charged).

## Payment

- {pay}
- Unpaid requests receive HTTP 402 with payment requirements in the `PAYMENT-REQUIRED` header.
  Retry with a signed payment in the `PAYMENT-SIGNATURE` header. Settlement details are returned
  in the `PAYMENT-RESPONSE` header. Payment is settled only for successful (2xx) responses.
- Any x402-compatible client (for example the official `x402` SDKs for TypeScript, Python or Go) can pay automatically.

## Scoring

Each metric is percentile-ranked against all London unit postcodes and combined into sub-scores:
{weights}

Composite grades: A >= 80, B >= 65, C >= 50, D >= 35, E < 35. `london_percentile` ranks the composite
against all London postcodes.

## Free endpoints

- [Agent card]({base}/.well-known/agent.json): machine-readable capabilities and pricing
- [OpenAPI specification]({base}/openapi.json)
- [Interactive documentation]({base}/docs)
- [Health]({base}/health): service and dataset status
- [Web app]({base}/app): London Property & ESG Risk Checker for people (free postcode check and area explorer; 3-page London Offer Pack PDF for a specific home)
- [London outward-code rankings](https://github.com/gianduja317/london-realestate-api/blob/main/LONDON_BOROUGH_RANKINGS.md): data-backed market and ESG comparisons

## Portfolio batch endpoint

- `POST {BATCH_PATH}` accepts a JSON body with `postcodes` (1-500 strings).
- Each successful result uses the single score response structure. Invalid and missing entries contain `input` and `error` fields.
- Summary fields: `requested`, `scored`, `not_found`, `mean_score`, and `median_score`.
- Price: $1.00 USDC per x402 batch. RapidAPI proxy requests can use the configured `X-RapidAPI-Proxy-Secret` bypass.
- A [RapidAPI subscription](https://rapidapi.com/) can meter calls by subscription plan; set the same private proxy secret in RapidAPI and Render.

## Data and licence

All source data is official UK government open data, used under the Open Government Licence v3.0
({OGL_V3_URL}), except TfL PTAL 2015, which is published under the Open Government Licence v2.0.

{ATTRIBUTION}

Sources:
{chr(10).join("- " + s for s in DATA_SOURCES)}

Dataset build: transactions {store.build_info.get("year_min")}-{store.build_info.get("year_max")}, through
{store.build_info.get("transactions_through")}; built {store.build_info.get("built_at")}. Full provenance: {base}/health

{DISCLAIMER}
"""


# ---------------------------------------------------------------------------
# x402 payment middleware (official x402 SDK, protocol v2)
# ---------------------------------------------------------------------------
X402_FACILITATOR_URL_EFFECTIVE = X402_FACILITATOR_URL
EVM_ADDRESS_RE = re.compile(r"^0x[0-9a-fA-F]{40}$")


def rapidapi_aware_payment_middleware(x402_dispatch):
    """Allow only configured RapidAPI proxy requests to bypass x402 on paid routes."""
    async def dispatch(request: Request, call_next):
        proxy_secret = request.headers.get("X-RapidAPI-Proxy-Secret", "")
        if (RAPIDAPI_PROXY_SECRET and request.url.path in PAID_PATHS
                and hmac.compare_digest(proxy_secret, RAPIDAPI_PROXY_SECRET)):
            return await call_next(request)
        return await x402_dispatch(request, call_next)
    return dispatch


def install_x402(app: FastAPI) -> None:
    """Attach the x402 payment middleware to the paid routes only.

    ENABLE_X402=false : nothing is installed; every route is free.
    ENABLE_X402=true  : paid routes require x402 unless a trusted RapidAPI proxy secret matches.
                        x402 settles only after a successful response.
    """
    global X402_FACILITATOR_URL_EFFECTIVE
    if not ENABLE_X402:
        return
    if not EVM_ADDRESS_RE.match(X402_PAY_TO) or int(X402_PAY_TO, 16) == 0:
        raise RuntimeError("ENABLE_X402=true requires X402_PAY_TO to be your EVM wallet address (0x + 40 hex).")
    if X402_PRICE_ATOMIC <= 0:
        raise RuntimeError("X402_PRICE_ATOMIC must be a positive integer (USDC atomic units, 6 decimals).")

    from x402 import x402ResourceServer
    from x402.http import HTTPFacilitatorClient, PaymentOption, RouteConfig
    from x402.http.middleware.fastapi import payment_middleware
    from x402.mechanisms.evm.exact import ExactEvmServerScheme

    # Facilitator: Coinbase CDP when API keys are present (required for Base mainnet),
    # otherwise the URL in X402_FACILITATOR_URL (default: https://x402.org/facilitator, testnet).
    if os.getenv("CDP_API_KEY_ID") and os.getenv("CDP_API_KEY_SECRET"):
        try:
            from cdp.x402 import create_facilitator_config
        except ImportError as exc:
            raise RuntimeError("CDP_API_KEY_ID is set but 'cdp-sdk' is not installed. "
                               "Run: pip install cdp-sdk") from exc
        fac_config = create_facilitator_config()
        X402_FACILITATOR_URL_EFFECTIVE = fac_config["url"]
        facilitator = HTTPFacilitatorClient(fac_config)
    else:
        facilitator = HTTPFacilitatorClient({"url": X402_FACILITATOR_URL})

    server = x402ResourceServer(facilitator)
    server.register(X402_NETWORK_CAIP, ExactEvmServerScheme())

    extensions = None
    try:  # optional: x402 Bazaar discovery metadata (needs jsonschema)
        from x402.extensions.bazaar import OutputConfig, declare_discovery_extension
        extensions = declare_discovery_extension(
            input={"postcode": EXAMPLE_POSTCODE},
            input_schema=INPUT_SCHEMA,
            output=OutputConfig(example=OUTPUT_EXAMPLE),
        )
    except Exception:
        extensions = None

    routes = {
        f"GET {SCORE_PATH}": RouteConfig(
            accepts=PaymentOption(
                scheme="exact",
                pay_to=X402_PAY_TO,
                price=f"${X402_PRICE_USD:f}",
                network=X402_NETWORK_CAIP,
                max_timeout_seconds=X402_MAX_TIMEOUT_SECONDS,
            ),
            description="London postcode investment & ESG risk score (0-100) with market metrics",
            mime_type="application/json",
            service_name="London Property Risk Score",
            tags=["real-estate", "london", "esg", "risk"],
            extensions=extensions,
        ),
        f"POST {BATCH_PATH}": RouteConfig(
            accepts=PaymentOption(
                scheme="exact",
                pay_to=X402_PAY_TO,
                price=f"${Decimal(BATCH_PRICE_ATOMIC) / Decimal(10**6):f}",
                network=X402_NETWORK_CAIP,
                max_timeout_seconds=X402_MAX_TIMEOUT_SECONDS,
            ),
            description="Batch London postcode investment and ESG risk scoring for up to 500 postcodes",
            mime_type="application/json",
            service_name="London Property Portfolio Risk Score",
            tags=["real-estate", "london", "portfolio", "batch", "esg", "risk"],
        ),
    }
    routes[f"POST {RENT_CHECK_PATH}"] = RouteConfig(
        accepts=PaymentOption(
            scheme="exact",
            pay_to=X402_PAY_TO,
            price=f"${X402_PRICE_USD:f}",
            network=X402_NETWORK_CAIP,
            max_timeout_seconds=X402_MAX_TIMEOUT_SECONDS,
        ),
        description="London rent check: a rent vs ONS local recorded rents or the borough average, with area context",
        mime_type="application/json",
        service_name="London Rent Check",
        tags=["real-estate", "london", "rent", "tenants"],
    )
    # Created once at start-up: queries the facilitator's /supported endpoint and exits
    # the process on a permanent misconfiguration (e.g. network not supported by facilitator).
    x402_dispatch = payment_middleware(routes, server)

    app.middleware("http")(rapidapi_aware_payment_middleware(x402_dispatch))


# ---------------------------------------------------------------------------
# Application assembly
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(_app: FastAPI):
    store.load(DATA_PATH)
    offer_pack.trend.load(TREND_PATH)
    rent_check.rents.load()
    london_map.maps.load()
    yield


app = FastAPI(
    title=SERVICE_NAME,
    version=API_VERSION,
    description=(
        "Institutional-grade location, market and ESG risk analytics for London residential property, "
        "derived from official UK government open data: HM Land Registry Price Paid Data (2019-2026), "
        "MHCLG EPC certificates, the ONS Postcode Directory, the English Indices of Deprivation 2025, "
        "DEFRA PM2.5, police.uk recorded crime and TfL PTAL.\n\n"
        "**Paid endpoints:** `GET /api/v1/london/score` ($0.05 USDC) and "
        "`POST /api/v1/london/batch` ($1.00 USDC, 1-500 postcodes) are metered via "
        "[x402](https://x402.org) on Base; a configured RapidAPI proxy secret also supports subscription billing. "
        "**Free endpoints:** `/api/v1/london/sample`, `/health`, `/.well-known/agent.json`, `/llms.txt`.\n\n"
        "**Data licence and attribution:** " + ATTRIBUTION + " Source data is used under the "
        f"[Open Government Licence v3.0]({OGL_V3_URL}); see `/health` for the dataset build details."
    ),
    lifespan=lifespan,
)
app.include_router(health_router)
app.include_router(discovery_router)
app.include_router(score_router)
app.include_router(rent_router)
web.configure(store=store, score_fn=london_score, attribution=ATTRIBUTION, normalize=normalize_postcode,
              rent_fn=run_rent_check)
app.include_router(web.web_router)  # free web app; not in PAID_PATHS, so x402/RapidAPI are unaffected
install_x402(app)  # applies only to PAID_PATHS (score_router and rent_router)


@app.get("/", include_in_schema=False)
def root(request: Request):
    """Browsers and link-preview crawlers get the web app; API clients keep getting the JSON index."""
    if web.wants_html(request):
        return HTMLResponse(web.render_app_html(request))
    base = public_base_url(request)
    return {"name": SERVICE_NAME, "version": API_VERSION, "docs": f"{base}/docs",
            "health": f"{base}/health", "agent_card": f"{base}/.well-known/agent.json",
            "llms_txt": f"{base}/llms.txt", "example": f"{base}{SCORE_PATH}?postcode=E20%201EJ",
            "web_app": f"{base}/app", "pricing": pricing_info()}
