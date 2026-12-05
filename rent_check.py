"""
rent_check.py
London Rent Check: compare a monthly rent with the official ONS borough average.

Data (built by scripts/ingest_rents.py, read here without pandas):
  data/london_rents.csv                 ONS Price Index of Private Rents: average monthly rent by
                                        borough, overall and for 1, 2, 3 and 4+ bedrooms
  data/london_boroughs.csv              borough names and centroids
  data/london_postcode_borough.parquet  postcode / outward code -> borough
  data/london_rents_meta.json           source, period, licence

What ONS publishes is an AVERAGE (mean) per borough. There are no quartiles and no room / studio
figures, so the verdict is "x% above / below the borough average", never a valuation of one home.
A borough with no published figure (currently the City of London) and a room / studio search return
`benchmark.available = false` with the reason, and everything else (area context, nearby boroughs,
checklist) is still returned.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional

import numpy as np
import pyarrow.parquet as pq
from pydantic import BaseModel, Field

import london_map
import offer_pack
from offer_pack import AMBER, GREY, INK, LIGHT, NAVY, RULE, SLATE, TEAL, _g, _haversine_km

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

PRODUCT_NAME = "London Tenant Check Pack"
DISCLAIMER = ("For informational purposes only. Area rent figures are not a valuation of an individual "
              "home, and this is not legal or financial advice.")

BEDROOM_LABEL = {"room": "room in a shared home", "studio": "studio", "1": "1-bed", "2": "2-bed",
                 "3": "3-bed", "4plus": "4+ bed"}
SHORT_LABEL = {**BEDROOM_LABEL, "room": "room"}
BENCH_KEYS = ("1", "2", "3", "4plus")            # what ONS publishes by size for a borough
LOCAL_KEYS = ("room", "studio") + BENCH_KEYS     # what ONS publishes for a postcode district (outward code)
REFERENCE_FOR = {"room": "1", "studio": "1"}     # nearest published size, shown for reference only
DISTRICT_CSV, DISTRICT_META = "london_rent_snapshot_outward.csv", "london_rent_snapshot_meta.json"
BOROUGH_RECORDED_CSV = "london_rent_snapshot_borough.csv"    # same ONS release, borough table
RECORDED_LEVELS = ("outward", "borough_recorded")           # verdicts that use ONS recorded rents (quartiles)
SMALL_SAMPLE_COUNT = 10       # ONS rounds counts to the nearest 10, so "10" means roughly 5 to 14 rents
# Rooms: advertised rents (bills included) sit well above ONS recorded rents. Checked in December 2026 against
# published advert averages for 51 London postcodes: adverts were typically 18% above the ONS median (middle half
# of areas +7% to +32%) and above the upper quartile in 24 of 35 areas. So a room up to 30% above the recorded
# range or median keeps its "above" verdict but is worded and coloured as usual for an advert, not as a warning.
# The published figures themselves are never changed.
ROOM_ADVERT_GAP_PCT = 30.0
ROOM_ADVERT_LABEL = "Above recorded rents, usual for a room advert"
ROOM_ADVERT_NOTE = ("Room adverts usually quote rent with bills included and are often 10% to 30% above these "
                    "recorded rents, so an advertised room somewhat above this level is common.")
VERDICT_TONE = {"below": "good", "around": "neutral", "above": "caution", "well_above": "caution"}
WEEKS_PER_YEAR, MONTHS_PER_YEAR = 52, 12

AROUND_PCT = 10.0             # within +/-10% of the borough average = "around average"
WELL_ABOVE_PCT = 25.0
NEARBY_MAX_KM = 10.0
NEARBY_MAX = 3
NEARBY_LOCAL_MAX_KM = 5.0     # room / studio with no local figure: nearby outward codes that have one
NEARBY_LOCAL_MAX = 4
WEEKLY_SUSPECT_RATIO = 0.45   # a "monthly" rent below 45% of the like-for-like average is probably weekly
WEEKLY_SUSPECT_FLOOR = 350.0  # room / studio (no like-for-like average): below this a month is probably weekly
MONTHLY_RENT_RANGE = (100.0, 50_000.0)
DEPOSIT_HIGH_RENT = 50_000    # Tenant Fees Act 2019: 6-week cap when annual rent is £50,000 or more
EPC_C_MIN_SCORE = offer_pack.EPC_C_MIN_SCORE
YIELD_HOME_M2 = 70            # "a 2-bed flat" on the free page
YIELD_BEDROOMS = "2"

# One set of verdict codes; the wording depends on what the rent was compared with.
VERDICT_LABELS = {
    "quartile_range": {      # outward code with published quartiles: below p25 / p25 to p75 / above p75
        "below": "Below the typical local range",
        "around": "Within the typical local range",
        "above": "Above the typical local range",
    },
    "median": {              # outward code with a median but no quartiles: +/-10% bands around the median
        "below": "Below the local median",
        "around": "Around the local median",
        "above": "Above the local median",
        "well_above": "Well above the local median",
    },
    "borough_mean": {        # fallback: +/-10% bands around the borough average
        "below": "Below the borough average",
        "around": "Around the borough average",
        "above": "Above the borough average",
        "well_above": "Well above the borough average",
    },
}
VERDICT_LABEL = VERDICT_LABELS["borough_mean"]


class RentCheckError(Exception):
    status_code = 422


class RentCheckNotFound(RentCheckError):
    status_code = 404


class RentCheckRequest(BaseModel):
    postcode: str = Field(..., max_length=16, description="London postcode ('E15 1AZ') or outward code ('E15')")
    rent: float = Field(..., gt=0, le=1_000_000, description="Rent in £, per month or per week (see rent_period)")
    rent_period: Literal["pcm", "pw"] = Field("pcm", description="pcm = per calendar month, pw = per week")
    bedroom_type: Literal["room", "studio", "1", "2", "3", "4plus"] = Field(
        ..., description="room, studio, or number of bedrooms (1, 2, 3, 4plus)")


def to_monthly(rent: float, period: str) -> float:
    return rent * WEEKS_PER_YEAR / MONTHS_PER_YEAR if period == "pw" else rent


# ---------------------------------------------------------------------------
# Reference data
# ---------------------------------------------------------------------------
def _read_recorded(path: Path, key: str) -> Dict[str, Dict[str, Dict[str, Optional[int]]]]:
    """ONS recorded rents (district or borough table): area -> rent type -> stats, usable rows only."""
    out: Dict[str, Dict[str, Dict[str, Optional[int]]]] = {}
    with path.open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            median = _to_int(r["median_rent_pcm"])
            if r["low_sample"] != "0" or median is None or r["bedrooms"] not in LOCAL_KEYS:
                continue
            p25, p75 = _to_int(r["p25_rent_pcm"]), _to_int(r["p75_rent_pcm"])
            if p25 is None or p75 is None or not p25 <= median <= p75:
                p25 = p75 = None          # a range is shown only when ONS published both ends
            out.setdefault(r[key], {})[r["bedrooms"]] = {
                "sample_count": _to_int(r["sample_count"]), "median": median,
                "mean": _to_int(r["mean_rent_pcm"]), "p25": p25, "p75": p75}
    return out


class RentStore:
    def __init__(self) -> None:
        self.loaded = False
        self.error: Optional[str] = None
        self.rents: Dict[str, Dict[str, Dict[str, Optional[float]]]] = {}
        self.boroughs: Dict[str, Dict[str, Any]] = {}
        self.meta: Dict[str, Any] = {}
        self._pc_keys = np.empty(0, dtype="S7")
        self._pc_codes = np.empty(0, dtype=np.int8)
        self._codes: List[str] = []
        self._outward: Dict[str, tuple] = {}
        # outward code -> rent type -> {sample_count, median, mean, p25, p75}; usable rows only (~1,300 small dicts)
        self.districts: Dict[str, Dict[str, Dict[str, Optional[int]]]] = {}
        self.district_meta: Dict[str, Any] = {}
        self.district_error: Optional[str] = None
        # borough code -> rent type -> same stats, from the same release's borough table
        self.borough_recorded: Dict[str, Dict[str, Dict[str, Optional[int]]]] = {}

    def load(self, data_dir: Path = DATA_DIR) -> None:
        self._load_districts(data_dir)
        try:
            rents: Dict[str, Dict[str, Dict[str, Optional[float]]]] = {}
            with (data_dir / "london_rents.csv").open(encoding="utf-8", newline="") as fh:
                for r in csv.DictReader(fh):
                    rents.setdefault(r["borough_code"], {})[r["bedrooms"]] = {
                        "mean": _to_float(r["mean_rent_gbp"]), "annual_change_pct": _to_float(r["annual_change_pct"])}
            boroughs: Dict[str, Dict[str, Any]] = {}
            with (data_dir / "london_boroughs.csv").open(encoding="utf-8", newline="") as fh:
                for r in csv.DictReader(fh):
                    boroughs[r["borough_code"]] = {"name": r["borough_name"], "lat": _to_float(r["lat"]),
                                                   "long": _to_float(r["long"])}
            meta = json.loads((data_dir / "london_rents_meta.json").read_text(encoding="utf-8"))

            # Lookup: ~333k postcodes as a sorted bytes array + int8 borough index (about 3 MB), not a dict.
            t = pq.read_table(data_dir / "london_postcode_borough.parquet", use_threads=False).unify_dictionaries()
            level = t.column("level").combine_chunks()
            is_pc = np.asarray(level.indices) == level.dictionary.to_pylist().index("postcode")
            bc = t.column("borough_code").combine_chunks()
            codes, idx = bc.dictionary.to_pylist(), np.asarray(bc.indices).astype(np.int8)
            keys = _fixed_keys(t.column("key").combine_chunks())
            share = t.column("share").to_numpy(zero_copy_only=False)
            del t
            pk, pi = keys[is_pc], idx[is_pc]
            order = np.argsort(pk, kind="stable")
            outward = {k.decode().strip(): (codes[i], round(float(s), 3))
                       for k, i, s in zip(keys[~is_pc], idx[~is_pc], share[~is_pc])}

            self.rents, self.boroughs, self.meta = rents, boroughs, meta
            self._pc_keys, self._pc_codes, self._codes, self._outward = pk[order], pi[order], codes, outward
            self.loaded, self.error = True, None
        except Exception as exc:  # keep the server up; rent routes answer 503 and /health reports why
            self.loaded, self.error = False, f"{type(exc).__name__}: {exc}"

    def _load_districts(self, data_dir: Path) -> None:
        """Local rents by outward code. Optional: without the file every check falls back to the borough average."""
        try:
            districts = _read_recorded(data_dir / DISTRICT_CSV, "outward_code")
            meta = json.loads((data_dir / DISTRICT_META).read_text(encoding="utf-8"))
            self.districts, self.district_meta, self.district_error = districts, meta, None
        except Exception as exc:
            self.districts, self.district_meta = {}, {}
            self.district_error = f"{type(exc).__name__}: {exc}"
        # the same release's borough table (optional): room / studio when the outward code has no figure
        self.borough_recorded = {}
        try:
            if self.districts:
                self.borough_recorded = _read_recorded(data_dir / BOROUGH_RECORDED_CSV, "borough_code")
        except Exception:
            self.borough_recorded = {}

    def district(self, outward: str, bedrooms: str) -> Optional[Dict[str, Optional[int]]]:
        return self.districts.get(outward, {}).get(bedrooms)

    def recorded_in_borough(self, code: str, bedrooms: str) -> Optional[Dict[str, Optional[int]]]:
        return self.borough_recorded.get(code, {}).get(bedrooms)

    def district_period_label(self) -> str:
        """'Apr 2025 – Mar 2026' for the rolling 12 months the local figures cover."""
        m = self.district_meta
        try:
            a = dt.date.fromisoformat(m["period_start"] + "-01")
            b = dt.date.fromisoformat(m["period_end"] + "-01")
            return f"{a:%b %Y} – {b:%b %Y}"
        except Exception:
            return "latest 12 months"

    def district_source(self) -> Dict[str, Any]:
        m = self.district_meta
        return {"source": m.get("source"), "source_url": m.get("source_page"), "release_date": m.get("published"),
                "period": f"{m.get('period_start')} to {m.get('period_end')}",
                "statistic": "median and quartiles of monthly private rents recorded over 12 months, not adjusted",
                "licence": m.get("licence"), "attribution": m.get("attribution")}

    def borough_source(self) -> Dict[str, Any]:
        return {k: self.meta.get(k) for k in ("source", "source_url", "release_date", "period", "statistic",
                                              "licence", "attribution")}

    def borough_for(self, compact: str, outward: str, kind: str) -> Optional[Dict[str, Any]]:
        """Exact borough for a known unit postcode, else the outward code's majority borough."""
        if kind == "full" and len(compact) <= 7:
            key = compact.ljust(7).encode()
            i = int(np.searchsorted(self._pc_keys, key))
            if i < len(self._pc_keys) and self._pc_keys[i] == key:
                return self._borough(self._codes[int(self._pc_codes[i])], "postcode", 1.0)
        hit = self._outward.get(outward)
        return self._borough(hit[0], "outward_majority", hit[1]) if hit else None

    def _borough(self, code: str, match: str, share: float) -> Dict[str, Any]:
        return {"code": code, "name": self.boroughs.get(code, {}).get("name", code), "match": match,
                "share_of_outward_postcodes": share}

    def mean(self, code: str, bedrooms: str) -> Optional[float]:
        return (self.rents.get(code, {}).get(bedrooms) or {}).get("mean")

    def period_label(self) -> str:
        p = self.meta.get("period")
        try:
            return dt.date.fromisoformat(p + "-01").strftime("%B %Y")
        except Exception:
            return p or "latest release"

    def health(self) -> Dict[str, Any]:
        return {"loaded": self.loaded, "error": self.error, "period": self.meta.get("period"),
                "release_date": self.meta.get("release_date"), "source": self.meta.get("source"),
                "boroughs_with_rent": sum(1 for c in self.rents if self.mean(c, "any") is not None),
                "postcodes_mapped": int(len(self._pc_keys)),
                "local_rents": {"error": self.district_error, "outward_codes": len(self.districts),
                                "cells": sum(len(v) for v in self.districts.values()),
                                "borough_cells": sum(len(v) for v in self.borough_recorded.values()),
                                "period": self.district_period_label() if self.districts else None,
                                "source": self.district_meta.get("source")}}


def _fixed_keys(col) -> np.ndarray:
    """Postcode keys as a space-padded 7-byte numpy array, without creating 333k Python strings."""
    try:
        import pyarrow as pa
        import pyarrow.compute as pc

        fixed = pc.utf8_rpad(col, 7, " ").cast(pa.binary()).cast(pa.binary(7))
        return np.frombuffer(fixed.buffers()[1], dtype="S7", count=len(fixed), offset=fixed.offset * 7).copy()
    except Exception:  # older pyarrow without this cast: slower, same result
        return np.array([k.ljust(7) for k in col.to_pylist()], dtype="S7")


def _to_float(s: Optional[str]) -> Optional[float]:
    try:
        return float(s) if s not in (None, "") else None
    except ValueError:
        return None


def _to_int(s: Optional[str]) -> Optional[int]:
    v = _to_float(s)
    return None if v is None or v <= 0 else int(round(v))


rents = RentStore()


# ---------------------------------------------------------------------------
# Computation
# ---------------------------------------------------------------------------
def _money(x: float) -> str:
    return f"£{int(round(x)):,}"


def _context(store, pc_rec, out_rec) -> Optional[dict]:
    """Area context from the existing summary data: unit postcode when it has a record, else outward code."""
    rec, level = (pc_rec, "postcode") if pc_rec else (out_rec, "outward")
    if not rec:
        return None
    sc = store.scorer

    def score(col):
        v = _g(rec, col)
        r = sc.metric_score(col, v) if v is not None else None
        return None if r is None else int(round(r))

    def val(col, nd=1):
        v = _g(rec, col)
        return None if v is None else round(v, nd)

    imd = _g(rec, "imd")
    return {
        "level": level,
        "ptal": val("ptal_mean"),
        "epc_efficiency": val("epc_current_eff_mean"),
        "crime_per_year": val("crime_total_mean", 0),
        "pm25_ug_m3": val("pm25_mean"),
        "imd_decile": None if imd is None else int(min(10, max(1, math.ceil(imd / offer_pack.IMD_N_LSOA * 10)))),
        # 0-100: share of London postcodes this place does better than
        "london_scores": {"transport": score("ptal_mean"), "safety": score("crime_total_mean"),
                          "energy": score("epc_current_eff_mean")},
    }


def _nearby(rs: RentStore, home_code: str, basis: str, home_mean: Optional[float], monthly: float,
            lat: Optional[float], lon: Optional[float]) -> dict:
    """Up to three boroughs within 10 km whose average rent (same size) is lower."""
    ref, ref_basis = (home_mean, "borough_average") if home_mean is not None else (monthly, "your_rent")
    rows = []
    for code, b in rs.boroughs.items():
        other = rs.mean(code, basis)
        if code == home_code or other is None or other >= ref:
            continue
        km = _haversine_km(lat, lon, b["lat"], b["long"])
        if km is None or km > NEARBY_MAX_KM:
            continue
        rows.append({"borough_code": code, "borough_name": b["name"], "distance_km": round(km, 1),
                     "mean_rent_gbp": int(other), "saving_per_month_gbp": int(round(ref - other))})
    rows.sort(key=lambda r: (-r["saving_per_month_gbp"], r["distance_km"]))
    return {"basis_bedrooms": basis, "saving_basis": ref_basis, "max_km": NEARBY_MAX_KM,
            "boroughs": rows[:NEARBY_MAX]}


def _nearby_local(store, rs: RentStore, outward: str, bedroom: str, lat: Optional[float],
                  lon: Optional[float]) -> dict:
    """The closest outward codes (within 5 km) where ONS publishes a figure for this rent type, nearest first.

    Used for a room or studio when the visitor's own outward code has no figure. Distances run from the
    postcode to each outward code's centre. The figures are shown as they are, never used for a verdict.
    """
    rows = []
    for code, types in rs.districts.items():
        r = types.get(bedroom)
        if code == outward or r is None:
            continue
        rec = store.get("outward", code) or {}
        km = _haversine_km(lat, lon, _g(rec, "lat"), _g(rec, "long"))
        if km is None or km > NEARBY_LOCAL_MAX_KM:
            continue
        rows.append({"outward_code": code, "distance_km": round(km, 1), "median_rent_gbp": r["median"],
                     "p25_rent_gbp": r["p25"], "p75_rent_gbp": r["p75"], "sample_count": r["sample_count"],
                     "small_sample": r["sample_count"] == SMALL_SAMPLE_COUNT,
                     "lat": round(float(_g(rec, "lat")), 5), "long": round(float(_g(rec, "long")), 5)})
    rows.sort(key=lambda r: (r["distance_km"], r["outward_code"]))
    return {"bedrooms": bedroom, "label": SHORT_LABEL[bedroom], "max_km": NEARBY_LOCAL_MAX_KM,
            "period_label": rs.district_period_label(), "areas": rows[:NEARBY_LOCAL_MAX]}


def _checklist(monthly: float, ctx: Optional[dict], borough_name: str) -> List[dict]:
    weekly = monthly * MONTHS_PER_YEAR / WEEKS_PER_YEAR
    cap_weeks = 6 if monthly * MONTHS_PER_YEAR >= DEPOSIT_HIGH_RENT else 5
    epc = (ctx or {}).get("epc_efficiency")
    epc_note = ""
    if epc is not None:
        epc_note = (f" Homes around here average {epc:.0f} out of 100 "
                    + ("(about a C or better)." if epc >= EPC_C_MIN_SCORE else
                       "(below a C), so ask what the bills have been."))
    return [
        {"topic": "No bidding wars", "status": "in_force", "law": "Renters' Rights Act 2025, from 1 May 2026",
         "text": "The landlord or agent must advertise one set rent and cannot ask for, encourage or accept an "
                 "offer above it. If you were asked to bid higher, you can report it to the council."},
        {"topic": "Rent in advance", "status": "in_force", "law": "Renters' Rights Act 2025, from 1 May 2026",
         "text": f"You cannot be asked for more than one month's rent upfront (about {_money(monthly)} here)."},
        {"topic": "Deposit", "status": "in_force", "law": "Tenant Fees Act 2019",
         "text": f"The deposit is capped at {cap_weeks} weeks' rent, about {_money(weekly * cap_weeks)} here, and "
                 f"must be protected in a government-approved scheme within 30 days. A holding deposit is capped "
                 f"at one week ({_money(weekly)}). Most other fees are banned."},
        {"topic": "Your tenancy", "status": "in_force", "law": "Renters' Rights Act 2025, from 1 May 2026",
         "text": "Tenancies are rolling (periodic) with no fixed term. The landlord needs a legal reason to end "
                 "it (no more 'no-fault' Section 21 notices), and you can leave by giving two months' notice."},
        {"topic": "Rent increases", "status": "in_force", "law": "Renters' Rights Act 2025, from 1 May 2026",
         "text": "Rent can go up once a year at most, using a formal Section 13 notice with at least two months' "
                 "warning. You can challenge an above-market increase at the First-tier Tribunal."},
        {"topic": "Energy rating (EPC)", "status": "planned", "law": "MEES Regulations today; EPC C planned for 2030",
         "text": "Ask for the Energy Performance Certificate. A rented home must be rated E or better today, and "
                 "the government plans to raise this to C by 2030." + epc_note},
        {"topic": "Damp and mould", "status": "planned", "law": "Awaab's Law, start date for private rentals not yet set",
         "text": "Awaab's Law, which sets deadlines for fixing damp and mould, is being extended to private "
                 "rentals but has no confirmed start date. Today the home must still be fit to live in. Look for "
                 "damp on the viewing and report problems in writing."},
        {"topic": "Council tax", "status": "in_force", "law": "Check the band on GOV.UK",
         "text": f"Look up the council tax band on GOV.UK before you sign and check the yearly charge with "
                 f"{borough_name} council. It is usually paid by the tenant on top of the rent."},
        {"topic": "Safety paperwork", "status": "in_force", "law": "Gas Safety and Electrical Safety regulations",
         "text": "Ask for the gas safety certificate (yearly) and the electrical safety report (every 5 years). "
                 "There must be a smoke alarm on every floor and a carbon monoxide alarm near a boiler or gas fire."},
        {"topic": "Pets, children and benefits", "status": "in_force", "law": "Renters' Rights Act 2025, from 1 May 2026",
         "text": "You can ask to keep a pet and the landlord must consider it reasonably. A landlord cannot refuse "
                 "you because you have children or receive benefits."},
    ]


def compute(store, normalize: Callable[[str], dict], inp: Dict[str, Any], rs: Optional[RentStore] = None) -> dict:
    """Everything the Rent Check shows. Raises RentCheckError (422) or RentCheckNotFound (404)."""
    rs = rs or rents
    pc = normalize(inp["postcode"])
    period = inp.get("rent_period") or "pcm"
    bedroom = inp["bedroom_type"]
    monthly = to_monthly(float(inp["rent"]), period)
    if not MONTHLY_RENT_RANGE[0] <= monthly <= MONTHLY_RENT_RANGE[1]:
        raise RentCheckError(f"A monthly rent of {_money(monthly)} is outside the range this tool supports "
                             f"({_money(MONTHLY_RENT_RANGE[0])} to {_money(MONTHLY_RENT_RANGE[1])}). "
                             f"Check the amount and whether it is per month (pcm) or per week (pw).")

    borough = rs.borough_for(pc["compact"], pc["outward"], pc["kind"])
    if borough is None:
        raise RentCheckNotFound(f"'{pc['formatted']}' is not a London postcode we have data for.")
    code = borough["code"]

    pc_rec = store.get("postcode", pc["compact"]) if pc["kind"] == "full" else None
    out_rec = store.get("outward", pc["outward"])
    ctx = _context(store, pc_rec, out_rec)
    loc = pc_rec or out_rec or {}
    centroid = rs.boroughs.get(code, {})
    lat = _g(loc, "lat") if _g(loc, "lat") is not None else centroid.get("lat")
    lon = _g(loc, "long") if _g(loc, "long") is not None else centroid.get("long")

    # 1) local figures for this outward code and rent type; 2) for a room or studio, the same ONS release's
    # figure for the whole borough; 3) for 1 to 4+ bed, the borough average (PIPR); 4) for a room or studio
    # with neither, no verdict: nearby outward codes that have a figure, and a whole 1-bed home for scale.
    outward, label = pc["outward"], SHORT_LABEL[bedroom]
    local = rs.district(outward, bedroom)
    own_missing = local is None and bedroom not in BENCH_KEYS        # room / studio with no figure for the outward code
    level, place = "outward", outward
    if own_missing:
        local = rs.recorded_in_borough(code, bedroom)
        level, place = "borough_recorded", borough["name"]
    b_basis = bedroom if bedroom in BENCH_KEYS else REFERENCE_FOR[bedroom]
    b_mean = rs.mean(code, b_basis)
    like_for_like = local is not None or bedroom in BENCH_KEYS
    local_ref = None if like_for_like else rs.district(outward, b_basis)
    basis = bedroom if like_for_like else b_basis
    warnings: List[str] = []
    notes: List[str] = []
    local_period = rs.district_period_label()

    bench: Dict[str, Any] = {
        "available": False, "reason": None,
        "level": level if local else "borough", "method": None,
        "area_label": place if local else borough["name"],
        "statistic": "average (mean) monthly rent",
        "basis_bedrooms": basis, "basis_label": BEDROOM_LABEL[basis], "like_for_like": like_for_like,
        "reference_rent_gbp": None, "median_rent_gbp": None, "p25_rent_gbp": None, "p75_rent_gbp": None,
        "mean_rent_gbp": None if b_mean is None else int(b_mean),
        "sample_count": None, "small_sample": False,
        "annual_change_pct": (rs.rents.get(code, {}).get(b_basis) or {}).get("annual_change_pct"),
        "difference_gbp": None, "difference_pct": None, "outside_range_gbp": None,
        "verdict": None, "verdict_label": None, "verdict_tone": None, "advert_allowance": False,
        "period": rs.meta.get("period"), "period_label": rs.period_label(),
        "notes": notes,
        # every rent type ONS publishes for this outward code (None where the sample is too small)
        "local_rents": ({k: rs.district(outward, k) for k in LOCAL_KEYS} if outward in rs.districts else None),
        "local_period_label": local_period if rs.districts else None,
        # the borough's figures from the same release, when the verdict uses them (room / studio only)
        "borough_recorded_rents": ({k: rs.recorded_in_borough(code, k) for k in LOCAL_KEYS}
                                   if level == "borough_recorded" and local else None),
        "borough_rents": {k: (None if rs.mean(code, k) is None else int(rs.mean(code, k)))
                          for k in ("any",) + BENCH_KEYS},
        "borough_period_label": rs.period_label(),
        # room / studio with no figure of its own: what a whole 1-bed home costs here, for scale only
        "size_reference": None,
    }
    if not like_for_like and (local_ref or b_mean is not None):
        bench["size_reference"] = (
            {"bedrooms": b_basis, "label": BEDROOM_LABEL[b_basis], "level": "outward", "area_label": outward,
             "median_rent_gbp": local_ref["median"], "p25_rent_gbp": local_ref["p25"],
             "p75_rent_gbp": local_ref["p75"], "period_label": f"{local_period}, ONS recorded rents"}
            if local_ref else
            {"bedrooms": b_basis, "label": BEDROOM_LABEL[b_basis], "level": "borough", "area_label": borough["name"],
             "mean_rent_gbp": int(b_mean), "period_label": rs.period_label()})
    nearby_local = (_nearby_local(store, rs, outward, bedroom, lat, lon)
                    if own_missing and rs.districts else None)
    reference: Optional[float] = None
    if local:
        reference = float(local["median"])
        diff = monthly - reference
        pct = 100.0 * diff / reference
        if local["p25"] is not None:
            method, p25, p75 = "quartile_range", local["p25"], local["p75"]
            verdict = "below" if monthly < p25 else "above" if monthly > p75 else "around"
            outside = monthly - p75 if monthly > p75 else monthly - p25 if monthly < p25 else 0.0
        else:
            method, outside = "median", None
            verdict = ("below" if pct < -AROUND_PCT else "around" if pct <= AROUND_PCT
                       else "above" if pct <= WELL_ABOVE_PCT else "well_above")
        small = local["sample_count"] == SMALL_SAMPLE_COUNT
        # a room advert a little above recorded rents is normal: keep the verdict, soften its wording and tone
        edge = local["p75"] if method == "quartile_range" else reference
        allowance = (bedroom == "room" and verdict in ("above", "well_above")
                     and monthly <= edge * (1 + ROOM_ADVERT_GAP_PCT / 100.0))
        bench.update({
            "available": True, "method": method,
            "statistic": ("median monthly rent and the middle half (25th to 75th percentile) of recorded rents"
                          if method == "quartile_range" else "median monthly rent of recorded rents"),
            "reference_rent_gbp": local["median"], "median_rent_gbp": local["median"],
            "p25_rent_gbp": local["p25"], "p75_rent_gbp": local["p75"], "mean_rent_gbp": local["mean"],
            "sample_count": local["sample_count"], "small_sample": small, "annual_change_pct": None,
            "difference_gbp": int(round(diff)), "difference_pct": round(pct, 1),
            "outside_range_gbp": None if outside is None else int(round(outside)),
            "verdict": verdict,
            "verdict_label": ROOM_ADVERT_LABEL if allowance else
            VERDICT_LABELS[method][verdict].replace(" local ", " local " if level == "outward" else " borough "),
            "verdict_tone": "neutral" if allowance else VERDICT_TONE[verdict], "advert_allowance": allowance,
            "period": rs.district_source()["period"], "period_label": f"{local_period}, ONS recorded rents",
        })
        if level == "borough_recorded":
            notes.append(f"ONS recorded too few {label} rents in {outward} to publish a figure, so this uses the "
                         f"{label} rents it recorded across {place}. Prices vary within a borough, so treat it as "
                         f"a guide.")
        if bedroom == "room":
            notes.append(ROOM_ADVERT_NOTE)
        notes.append(f"These are rents ONS recorded as actually agreed ({local_period}), including existing "
                     f"tenancies, shown unadjusted. Asking rents on property portals today may be higher.")
        if small:
            notes.append(f"Small {'local ' if level == 'outward' else ''}sample: ONS rounds counts to the nearest 10, so the {place} {label} figure "
                         f"rests on roughly 5 to 14 rents. Treat it as a rough guide.")
    elif bedroom not in BENCH_KEYS:
        found = nearby_local["areas"] if nearby_local else []
        bench["reason"] = (f"ONS recorded too few {label} rents in {outward} or across {borough['name']} to "
                           f"publish a figure"
                           + (f", so there is no verdict here. Recorded {label} rents in nearby postcode areas are "
                              f"listed below as a rough guide." if found else
                              f", and no postcode area within {NEARBY_LOCAL_MAX_KM:.0f} km has one either, so there "
                              f"is no verdict here."))
        ref = bench["size_reference"]
        ref_v = None if ref is None else ref.get("median_rent_gbp") or ref.get("mean_rent_gbp")
        if ref_v is not None and monthly > ref_v:
            warnings.append(f"This {label} costs more than a typical whole 1-bed home in {ref['area_label']} "
                            f"({_money(ref_v)} a month).")
    elif b_mean is None:
        bench["reason"] = (f"Insufficient official sample: ONS does not publish a local {label} rent for {outward} "
                           f"or an average rent for {borough['name']}"
                           + (f" {BEDROOM_LABEL[b_basis]} homes." if rs.mean(code, "any") else "."))
    else:
        reference = float(b_mean)
        diff = monthly - b_mean
        pct = 100.0 * diff / b_mean
        verdict = ("below" if pct < -AROUND_PCT else "around" if pct <= AROUND_PCT
                   else "above" if pct <= WELL_ABOVE_PCT else "well_above")
        bench.update({"available": True, "method": "borough_mean", "reference_rent_gbp": int(b_mean),
                      "difference_gbp": int(round(diff)), "difference_pct": round(pct, 1),
                      "verdict": verdict, "verdict_label": VERDICT_LABELS["borough_mean"][verdict],
                      "verdict_tone": VERDICT_TONE[verdict]})
        if rs.districts:
            notes.append(f"ONS has too few recorded {label} rents in {outward} to publish a local figure, so this "
                         f"uses the {borough['name']} borough average for {rs.period_label()}.")
    suspect = (monthly < WEEKLY_SUSPECT_RATIO * reference if reference is not None
               else monthly < WEEKLY_SUSPECT_FLOOR)
    if period == "pcm" and suspect:
        warnings.append(f"{_money(monthly)} a month is very low for London. If the listing shows a weekly rent, "
                        f"switch to 'pw'.")
    if borough["match"] == "outward_majority" and borough["share_of_outward_postcodes"] < 0.8:
        warnings.append(f"{pc['outward']} covers more than one borough. We used {borough['name']}, which has "
                        f"{round(100 * borough['share_of_outward_postcodes'])}% of its postcodes"
                        + (". Enter the full postcode for an exact match." if pc["kind"] == "outward" else "."))

    weekly = monthly * MONTHS_PER_YEAR / WEEKS_PER_YEAR
    cap_weeks = 6 if monthly * MONTHS_PER_YEAR >= DEPOSIT_HIGH_RENT else 5
    return {
        "postcode": pc["formatted"],
        "outward_code": pc["outward"],
        "borough": borough,
        # centre of the postcode (or of the outward code), for the map
        "location": None if lat is None or lon is None else {"lat": round(float(lat), 5), "long": round(float(lon), 5)},
        "input": {"rent": round(float(inp["rent"]), 2), "rent_period": period,
                  "monthly_rent_gbp": int(round(monthly)), "weekly_rent_gbp": int(round(weekly)),
                  "bedroom_type": bedroom, "bedroom_label": BEDROOM_LABEL[bedroom]},
        "benchmark": bench,
        "context": ctx,
        "cheaper_boroughs": (_nearby(rs, code, b_basis, b_mean, monthly, lat, lon) if bedroom in BENCH_KEYS else
                             {"basis_bedrooms": b_basis, "saving_basis": None, "max_km": NEARBY_MAX_KM, "boroughs": [],
                              "skipped": f"ONS borough averages cover whole 1- to 4+ bedroom homes only, so there "
                                         f"is no borough comparison for a {label}."}),
        "nearby_local": nearby_local,
        "deposit": {"cap_weeks": cap_weeks, "max_deposit_gbp": int(round(weekly * cap_weeks)),
                    "max_holding_deposit_gbp": int(round(weekly)), "max_rent_in_advance_gbp": int(round(monthly))},
        "checklist": _checklist(monthly, ctx, borough["name"]),
        "warnings": warnings,
        # what the verdict (or, for a room / studio with no figure, the figures shown) is based on
        "source": rs.district_source() if local or (not like_for_like and rs.districts) else rs.borough_source(),
        "borough_source": rs.borough_source(),                              # the borough averages shown alongside
        "disclaimer": DISCLAIMER,
    }


def gross_yield(store, outward: str, rs: Optional[RentStore] = None) -> Optional[dict]:
    """Rough gross yield for the Buy page: borough 2-bed average rent vs the area's price for a 70 m² home."""
    rs = rs or rents
    if not rs.loaded:
        return None
    borough = rs.borough_for("", outward, "outward")
    price_m2 = _g(store.get("outward", outward), "priceper_median_3y")
    if borough is None or price_m2 is None:
        return None
    rent = rs.mean(borough["code"], YIELD_BEDROOMS)
    if rent is None:
        return None
    price = price_m2 * YIELD_HOME_M2
    return {"pct": round(100.0 * rent * MONTHS_PER_YEAR / price, 1), "monthly_rent_gbp": int(rent),
            "price_gbp": int(round(price, -3)), "home_m2": YIELD_HOME_M2, "bedrooms": YIELD_BEDROOMS,
            "borough_name": borough["name"], "rent_period_label": rs.period_label()}


# ---------------------------------------------------------------------------
# Borough explorer ("Find an area" in Rent mode)
# ---------------------------------------------------------------------------
BOROUGH_METRICS = {"ptal": ("ptal_mean", 2), "crime_per_year": ("crime_total_mean", 0),
                   "epc_efficiency": ("epc_current_eff_mean", 1), "pm25": ("pm25_mean", 2)}
_borough_cache: Dict[str, Any] = {"key": None, "rows": [], "excluded": []}


def borough_rows(store, rs: Optional[RentStore] = None) -> tuple:
    """(rows, excluded): one row per borough that has an ONS rent, plus the boroughs left out.

    Transport, crime, EPC and PM2.5 are simple (unweighted) means over the borough's unit postcodes in the
    summary data, i.e. postcodes with at least one recorded sale. Weighting by sales would tilt each
    borough towards its new-build areas. Computed once per data load from arrays already in memory.
    """
    rs = rs or rents
    key = (id(store.scorer), id(rs._pc_keys))
    if _borough_cache["key"] == key:
        return _borough_cache["rows"], _borough_cache["excluded"]

    idx = store.index.get("postcode", {})
    keys = np.array([k.ljust(7) for k in idx], dtype="S7")
    rows_i = np.fromiter(idx.values(), dtype=np.int64, count=len(idx))
    pos = np.searchsorted(rs._pc_keys, keys)
    pos[pos >= len(rs._pc_keys)] = 0
    hit = rs._pc_keys[pos] == keys if len(keys) else np.zeros(0, dtype=bool)
    b = rs._pc_codes[pos].astype(np.int64)
    n_codes = len(rs._codes)
    means: Dict[str, np.ndarray] = {}
    for name, (col, _) in BOROUGH_METRICS.items():
        v = store.columns[col][rows_i].astype(np.float64)
        ok = hit & ~np.isnan(v)
        total = np.bincount(b[ok], weights=v[ok], minlength=n_codes)
        count = np.bincount(b[ok], minlength=n_codes)
        means[name] = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    n_pc = np.bincount(b[hit], minlength=n_codes)

    rows, excluded = [], []
    for i, code in enumerate(rs._codes):
        name = rs.boroughs.get(code, {}).get("name", code)
        if all(rs.mean(code, k) is None for k in BENCH_KEYS):
            excluded.append({"borough_code": code, "borough_name": name,
                             "reason": "ONS publishes no average rent for this borough."})
            continue
        row: Dict[str, Any] = {"borough_code": code, "borough_name": name}
        for k in BENCH_KEYS:
            cell = rs.rents.get(code, {}).get(k) or {}
            row[f"rent_{k}"] = None if cell.get("mean") is None else int(cell["mean"])
            row[f"rent_change_pct_{k}"] = cell.get("annual_change_pct")
        for metric, (_, nd) in BOROUGH_METRICS.items():
            v = float(means[metric][i])
            row[metric] = None if math.isnan(v) else (int(round(v)) if nd == 0 else round(v, nd))
        row["n_postcodes"] = int(n_pc[i])
        rows.append(row)
    rows.sort(key=lambda r: r["borough_name"])
    excluded.sort(key=lambda r: r["borough_name"])
    _borough_cache.update(key=key, rows=rows, excluded=excluded)
    return rows, excluded


BOROUGH_COLUMNS = (["borough_code", "borough_name"] + [f"rent_{k}" for k in BENCH_KEYS]
                   + [f"rent_change_pct_{k}" for k in BENCH_KEYS] + list(BOROUGH_METRICS) + ["n_postcodes"])
BOROUGH_SORT_KEYS = set(BOROUGH_COLUMNS) - {"borough_code"}


def borough_notes(attribution: str, rs: Optional[RentStore] = None) -> List[str]:
    """Lines printed under a CSV of the borough list (the page builds its own CSV from the rows it shows)."""
    meta = (rs or rents).meta
    return [f"Rents: {meta.get('source')}, {meta.get('period')}, {meta.get('statistic')} (GBP per month).",
            "Transport (PTAL), recorded crime, EPC and PM2.5: mean of the borough's postcodes.",
            DISCLAIMER, f"{meta.get('attribution')} {attribution}"]


def filter_borough_rows(rows: List[dict], min_ptal=None, max_crime=None, min_epc=None,
                        sort: str = "borough_name", order: str = "asc") -> List[dict]:
    def ok(r):
        return ((min_ptal is None or (r["ptal"] is not None and r["ptal"] >= min_ptal))
                and (max_crime is None or (r["crime_per_year"] is not None and r["crime_per_year"] <= max_crime))
                and (min_epc is None or (r["epc_efficiency"] is not None and r["epc_efficiency"] >= min_epc)))

    out = [r for r in rows if ok(r)]
    if sort in BOROUGH_SORT_KEYS:
        present = [r for r in out if r[sort] is not None]
        missing = [r for r in out if r[sort] is None]       # no figure: always last
        out = sorted(present, key=lambda r: (r[sort], r["borough_name"]), reverse=order == "desc") + missing
    return out


# ---------------------------------------------------------------------------
# PDF: 2-page Tenant Check Pack (same look as the Offer Pack)
# ---------------------------------------------------------------------------
MAP_W = 50.0                                   # width of the small map on page 1, in mm
MAP_HOME, MAP_NEAR, MAP_NUMBER = (213, 219, 229), (185, 237, 228), (17, 94, 89)
VERDICT_COLOUR = {"below": (21, 128, 61), "around": TEAL, "above": AMBER, "well_above": (185, 28, 28)}
STATUS_LABEL = {"in_force": "In force", "planned": "Planned"}


class _TenantDoc(offer_pack._Doc):
    N_PAGES = 2

    def __init__(self, c: dict, attribution: str):
        super().__init__(c, attribution)
        self.pdf.set_title(f"{PRODUCT_NAME} - {c['postcode']}")

    def page(self, n: int, title: str) -> float:
        c, pdf, M = self.c, self.pdf, self.M
        pdf.add_page()
        pdf.set_fill_color(*NAVY)
        pdf.rect(0, 0, self.W, 22, style="F")
        white, pale = (255, 255, 255), (203, 213, 225)
        self.text(M, 6, self.cw, 6, PRODUCT_NAME, 14, True, white)
        b = c["benchmark"]
        local = b["level"] in RECORDED_LEVELS
        recorded = not local and not b["like_for_like"] and bool(b.get("local_period_label"))  # room / studio, no figure
        self.text(M, 13.5, self.cw, 5, "Official UK government open data"
                  + ("" if local or recorded else " · borough averages"), 8, False, pale)
        self.text(M, 6, self.cw, 6, f"{c['postcode']} · {c['input']['bedroom_label']}", 11, True, white, "R")
        self.text(M, 13.5, self.cw, 5, f"Generated {dt.date.today():%d %B %Y} · "
                  + (b["period_label"] if local else f"recorded rents {b['local_period_label']}" if recorded
                     else f"rents for {b['period_label']}"),
                  8, False, pale, "R")
        self.text(M, 28, self.cw, 8, f"{n}  {title}", 16, True, NAVY)
        pdf.set_draw_color(*RULE)
        pdf.line(M, 284, self.W - M, 284)
        self.para(M, 285, self.cw - 24, 3.3, DISCLAIMER, 6.6, False, SLATE)
        self.text(M, 285, self.cw, 3.3, f"Page {n} of {self.N_PAGES}", 6.6, False, SLATE, "R")
        return 39.0

    def box(self, y, h, fill=LIGHT):
        self.pdf.set_fill_color(*fill)
        self.pdf.rect(self.M, y, self.cw, h, style="F")

    def badge(self, cx: float, cy: float, n: int) -> None:
        """Numbered dot beside a borough in the list; the same number marks it on the map."""
        self.pdf.set_fill_color(*MAP_NUMBER)
        self.pdf.ellipse(cx - 1.9, cy - 1.9, 3.8, 3.8, style="F")
        self.text(cx - 1.9, cy - 1.9, 3.8, 3.8, str(n), 6.3, True, (255, 255, 255), "C")

    def fitted(self, x, y, w, h, s, size, bold, colour) -> None:
        """One line of text, set slightly smaller when it would not fit in w."""
        self.font(size, bold, colour)
        while size > 7 and self.pdf.get_string_width(s) > w:
            size -= 0.3
            self.font(size, bold, colour)
        self.text(x, y, w, h, s, size, bold, colour)

    def area_map(self, x: float, y: float, w: float) -> float:
        """Where the postcode is, its borough and the boroughs listed beside the map. Returns the bottom edge."""
        c, pdf = self.c, self.pdf
        near = c["cheaper_boroughs"]["boroughs"]
        areas = (c.get("nearby_local") or {}).get("areas") or []
        fills = {c["borough"]["code"]: MAP_HOME}
        marks = []
        for i, r in enumerate(near, 1):
            fills[r["borough_code"]] = MAP_NEAR
            marks.append({"code": r["borough_code"], "rgb": MAP_NUMBER, "r": 1.6, "label": i})
        for i, a in enumerate(areas, 1):
            marks.append({"lat": a["lat"], "long": a["long"], "rgb": MAP_NUMBER, "r": 1.6, "label": i})
        marks.append({"lat": c["location"]["lat"], "long": c["location"]["long"], "rgb": AMBER, "r": 1.3})
        y += london_map.maps.draw(pdf, x, y, w, fills, marks) + 1
        y = self.para(x, y, w, 3.1, f"Orange dot: {c['outward_code']}. Grey: {c['borough']['name']}."
                      + (" Green: the boroughs listed." if near else " Numbers: the areas listed." if areas else ""),
                      6.4, False, SLATE) + 0.6
        label = f"Open {c['outward_code']} in Google Maps"
        self.text(x, y, w, 3.6, label, 7, True, TEAL)
        link_w = pdf.get_string_width(label) + 1
        pdf.set_draw_color(*TEAL)
        pdf.set_line_width(0.15)
        pdf.line(x + 0.4, y + 3.5, x + link_w - 0.4, y + 3.5)
        pdf.link(x, y, link_w, 3.8, london_map.google_maps_url(c["outward_code"]))
        return y + 4.2

    def borough_chart(self, y: float) -> float:
        c, pdf, M, cw = self.c, self.pdf, self.M, self.cw
        b, inp, bor = c["benchmark"], c["input"], c["borough"]
        y = self.h2(y, f"Average monthly rents in {bor['name']} ({b['borough_period_label']})")
        rows = [(k, b["borough_rents"].get(k)) for k in BENCH_KEYS]
        top = max([v for _, v in rows if v] + ([inp["monthly_rent_gbp"]] if b["like_for_like"] else []), default=1) * 1.08
        label_w, bar_x = 26, M + 28
        bar_w = cw - 28 - 24
        for k, v in rows:
            mine = k == b["basis_bedrooms"]
            self.text(M, y, label_w, 6, BEDROOM_LABEL[k], 9, mine, INK)
            pdf.set_fill_color(*LIGHT)
            pdf.rect(bar_x, y + 0.8, bar_w, 4.4, style="F")
            if v:
                pdf.set_fill_color(*(NAVY if mine else GREY))
                pdf.rect(bar_x, y + 0.8, bar_w * v / top, 4.4, style="F")
                self.text(bar_x + bar_w + 2, y, 22, 6, _money(v), 9, mine, INK)
            else:
                self.text(bar_x + 2, y, bar_w, 6, "insufficient official sample", 8, False, SLATE)
            if mine and b["like_for_like"]:
                self.marker(bar_x + bar_w * min(inp["monthly_rent_gbp"], top) / top, y)
            y += 7.2
        return self.para(M, y + 0.5, cw, 3.8, "Orange line = your rent." if b["like_for_like"] else
                         f"Whole homes only. There is no official {SHORT_LABEL[inp['bedroom_type']]} figure here, so "
                         f"your rent is not marked on these.", 7.5, False, SLATE) + 5

    def marker(self, x: float, y: float) -> None:
        pdf = self.pdf
        pdf.set_draw_color(*AMBER)
        pdf.set_line_width(0.7)
        pdf.line(x, y - 0.4, x, y + 6.4)
        pdf.set_line_width(0.2)

    def local_chart(self, y: float) -> float:
        """Six rent types for the outward code: a band from the 25th to 75th percentile, a tick at the median.

        For a room or studio with no figure of its own the chart still shows the other sizes, with nothing marked.
        """
        c, pdf, M, cw = self.c, self.pdf, self.M, self.cw
        b, inp = c["benchmark"], c["input"]
        marked = b["like_for_like"]
        period = b["period_label"] if marked else f"{b['local_period_label']}, ONS recorded rents"
        whole = b["level"] == "borough_recorded"              # the borough's figures from the same release
        y = self.h2(y, f"Typical monthly rents in {b['area_label'] if whole else c['outward_code']} ({period})")
        rows = [(k, ((b["borough_recorded_rents"] if whole else b["local_rents"]) or {}).get(k)) for k in LOCAL_KEYS]
        # a range chart, so the axis need not start at zero: it runs from just under the lowest figure
        mine_v = inp["monthly_rent_gbp"]
        yours = [mine_v] if marked else []
        lo = min([(r["p25"] or r["median"]) for _, r in rows if r] + yours) * 0.85
        hi = max([(r["p75"] or r["median"]) for _, r in rows if r] + yours) * 1.05
        label_w, bar_x = 26, M + 28
        bar_w = cw - 28 - 46

        def at(v):
            return bar_x + bar_w * (min(max(v, lo), hi) - lo) / (hi - lo)
        for k, r in rows:
            mine = marked and k == b["basis_bedrooms"]
            self.text(M, y, label_w, 5.6, SHORT_LABEL[k].capitalize(), 9, mine, INK)
            pdf.set_fill_color(*LIGHT)
            pdf.rect(bar_x, y + 0.7, bar_w, 4.2, style="F")
            if r:
                pdf.set_fill_color(*(NAVY if mine else GREY))
                mx = at(r["median"])
                if r["p25"] is not None:
                    x0 = at(r["p25"])
                    pdf.rect(x0, y + 0.7, max(at(r["p75"]) - x0, 0.8), 4.2, style="F")
                    pdf.set_draw_color(255, 255, 255)
                    pdf.set_line_width(0.45)
                    pdf.line(mx, y + 0.9, mx, y + 4.7)
                    pdf.set_line_width(0.2)
                    rng = f"{_money(r['p25'])} to {_money(r['p75'])}"
                else:
                    pdf.rect(mx - 0.5, y + 0.7, 1.0, 4.2, style="F")
                    rng = "median only"
                self.text(bar_x + bar_w + 2, y, 15, 5.6, _money(r["median"]), 9, mine, INK)
                self.text(bar_x + bar_w + 17, y, 29, 5.6, rng, 7.2, False, SLATE, "R")
            else:
                self.text(bar_x + 2, y, bar_w, 5.6, "too few recorded rents", 7.6, False, SLATE)
            if mine:
                self.marker(at(mine_v), y - 0.2)
            y += 6.3
        return self.para(M, y + 0.5, cw, 3.7, "Bar = the middle half of recorded rents (25th to 75th percentile); "
                         "white line and figure = median; " + ("orange line = your rent. Rooms are rooms in shared homes."
                         if marked else f"there is no {SHORT_LABEL[inp['bedroom_type']]} figure here, so your rent is "
                         f"not marked."), 7.5, False, SLATE) + 4.5

    # -- page 1: the rent ---------------------------------------------------
    def page1(self):
        c, pdf, M, cw = self.c, self.pdf, self.M, self.cw
        b, inp, bor = c["benchmark"], c["input"], c["borough"]
        y = self.page(1, "Is this rent fair?")

        local = b["level"] in RECORDED_LEVELS
        area, size, mine = b["area_label"], SHORT_LABEL[b["basis_bedrooms"]], inp["monthly_rent_gbp"]

        # headline
        if not b["available"]:
            line = b["reason"] or ""
            ref = b.get("size_reference")
            if ref:
                what = SHORT_LABEL[inp["bedroom_type"]]
                line += (f" For scale, a whole {ref['label']} home in {ref['area_label']} "
                         + ((f"typically rents for {_money(ref['p25_rent_gbp'])} to {_money(ref['p75_rent_gbp'])} a "
                             f"month (median {_money(ref['median_rent_gbp'])})." if ref["p25_rent_gbp"] is not None else
                             f"has a median rent of {_money(ref['median_rent_gbp'])} a month.")
                            if ref["level"] == "outward" else f"rents for {_money(ref['mean_rent_gbp'])} a month on average.")
                         + f" A {what} usually costs less than a whole home.")
        elif b["method"] == "quartile_range":
            out = b["outside_range_gbp"]
            line = (f"Typical {size} rent in {area}: {_money(b['p25_rent_gbp'])} to {_money(b['p75_rent_gbp'])} a "
                    f"month (the middle half of about {b['sample_count']} recorded rents; median "
                    f"{_money(b['median_rent_gbp'])}). "
                    + ("Yours is inside that range." if out == 0 else
                       f"Yours is {_money(abs(out))} {'above the top' if out > 0 else 'below the bottom'} of it."))
        else:
            d = b["difference_gbp"]
            what = (f"Median {size} rent in {area}: {_money(b['median_rent_gbp'])} a month (about "
                    f"{b['sample_count']} recorded rents, too few for ONS to publish a range)"
                    if local else
                    f"{area} average for a {size} home: {_money(b['mean_rent_gbp'])} a month")
            line = what + (". Yours matches it." if d == 0 else
                           f". Yours is {_money(abs(d))} ({abs(b['difference_pct']):.0f}%) "
                           f"{'above' if d > 0 else 'below'} that.")
        if b["advert_allowance"]:
            line += " Room adverts usually include bills, so a gap of this size is common."
        box_h = 19.5 + self.measure(cw - 10, 4.3, line, 9) + 2.5
        self.box(y, box_h)
        colour = SLATE if b["advert_allowance"] else VERDICT_COLOUR.get(b["verdict"], SLATE)
        pdf.set_fill_color(*colour)
        pdf.rect(M, y, 1.6, box_h, style="F")
        head = b["verdict_label"] or (f"No official {SHORT_LABEL[inp['bedroom_type']]} rent for {c['outward_code']}"
                                      if not b["like_for_like"] else "No official figure")
        self.text(M + 5, y + 3, cw - 10, 6, head, 15, True, colour)
        rent_line = f"Your rent: {_money(mine)} a month"
        if inp["rent_period"] == "pw":
            rent_line += f" ({_money(inp['rent'])} a week × 52 ÷ 12)"
        self.text(M + 5, y + 11, cw - 10, 5, rent_line, 10.5, True, INK)
        self.para(M + 5, y + 17.5, cw - 10, 4.3, line, 9, False, INK)
        y += box_h + 4

        basis = "exact postcode" if bor["match"] == "postcode" else f"most of {c['outward_code']} is in this borough"
        small = f"Borough: {bor['name']} ({basis}). " + (" ".join(b["notes"]) if b["notes"] else "")
        if not local and b["like_for_like"]:
            small += (" " if b["notes"] else "") + ("An average covers every home of that size in the borough, new "
                                                    "lets and existing tenancies, so a newly advertised or "
                                                    "better-located home often costs more.")
        y = self.para(M, y, cw, 3.7, small, 7.6, False, SLATE) + 3.5

        if local or (not b["like_for_like"] and b["local_rents"]):
            y = self.local_chart(y)
        else:
            y = self.borough_chart(y)

        # cheaper boroughs: the list on the left, a small map of where they are on the right
        near, nl = c["cheaper_boroughs"], c.get("nearby_local")
        y = self.h2(y, f"Recorded {nl['label']} rents nearby ({nl['period_label']})" if nl else
                    "Where this is" if near.get("skipped") else
                    f"Nearby boroughs with a lower average ({BEDROOM_LABEL[near['basis_bedrooms']]})")
        mapped = london_map.maps.loaded and bool(c.get("location"))
        col, top = (cw - MAP_W - 6, y) if mapped else (cw, y)       # width left for the list
        if nl and nl["areas"]:
            x_name, x_km, x_rent = (M + 5.5, M + col * 0.30, M + col * 0.48) if mapped else (M, M + 40, M + 70)
            for i, a in enumerate(nl["areas"], 1):
                if mapped:
                    self.badge(M + 1.9, y + 2.75, i)
                self.text(x_name, y, x_km - x_name - 1, 5.5, a["outward_code"], 9.5, True, INK)
                self.text(x_km, y, 30, 5.5, f"{a['distance_km']:.1f} km", 8.5, False, SLATE)
                self.text(x_rent, y, 60, 5.5, f"median {_money(a['median_rent_gbp'])}", 9.5, True, INK)
                rng = (f"{_money(a['p25_rent_gbp'])} to {_money(a['p75_rent_gbp'])}" if a["p25_rent_gbp"] is not None
                       else f"about {a['sample_count']} rents")
                self.text(M, y, col, 5.5, rng, 8.5, False, SLATE, "R")
                y += 6.2
            y = self.para(M, y + 0.5, col, 3.8, f"Postcode areas within {nl['max_km']:.0f} km where ONS published a "
                          f"{nl['label']} figure, nearest first; range = the middle half of recorded rents. Small "
                          f"samples, so a rough guide, not a verdict."
                          + (" Room adverts usually include bills and are often 10% to 30% higher."
                             if nl["bedrooms"] == "room" else ""), 7.5, False, SLATE)
        elif nl:
            y = self.para(M, y, col, 4.2, f"No postcode area within {nl['max_km']:.0f} km has a published "
                          f"{nl['label']} figure.", 8.5, False, SLATE)
        elif near.get("skipped"):
            y = self.para(M, y, col, 4.2, near["skipped"], 8.5, False, SLATE)
        elif near["boroughs"]:
            versus = "the " + bor["name"] + " average" if near["saving_basis"] == "borough_average" else "your rent"
            x_name, x_km, x_rent = (M + 5.5, M + col * 0.42, M + col * 0.56) if mapped else (M, M + 70, M + 100)
            for i, r in enumerate(near["boroughs"], 1):
                if mapped:
                    self.badge(M + 1.9, y + 2.75, i)
                self.fitted(x_name, y, x_km - x_name - 1, 5.5, r["borough_name"], 9.5, True, INK)
                self.text(x_km, y, 30, 5.5, f"{r['distance_km']:.1f} km" + ("" if mapped else " away"), 8.5, False, SLATE)
                self.text(x_rent, y, 40, 5.5, f"{_money(r['mean_rent_gbp'])} a month", 9.5, False, INK)
                self.text(M, y, col, 5.5, f"{_money(r['saving_per_month_gbp'])} less", 9.5, True, (21, 128, 61), "R")
                y += 6.2
            y = self.para(M, y + 0.5, col, 3.8, f"Within {near['max_km']:.0f} km, compared with {versus}. Borough "
                          f"averages for {b['borough_period_label']}"
                          + (", a separate ONS series that is not comparable with the local figures above" if local else "")
                          + ". Homes differ between boroughs, so treat this as where to look, not a guaranteed "
                          "saving.", 7.5, False, SLATE)
        else:
            y = self.para(M, y, col, 4.2, f"No borough within {near['max_km']:.0f} km has a lower published "
                          f"average for this size.", 8.5, False, SLATE)
        if mapped:
            y = max(y, self.area_map(M + cw - MAP_W, top, MAP_W))
        y += 5

        # area context
        ctx = c["context"]
        y = self.h2(y, "Living here")
        if ctx:
            ls = ctx["london_scores"]

            def better(v, what):
                return "" if v is None else f" · better than {v}% of London postcodes"
            items = [
                ("Public transport", None if ctx["ptal"] is None else f"TfL score {ctx['ptal']:.1f} of 6.5"
                 + better(ls["transport"], "transport")),
                ("Recorded crime", None if ctx["crime_per_year"] is None else f"{ctx['crime_per_year']:,.0f} a year "
                 f"nearby" + better(ls["safety"], "safety")),
                ("Energy efficiency", None if ctx["epc_efficiency"] is None else f"EPC score "
                 f"{ctx['epc_efficiency']:.0f} of 100 (69+ is about a C)" + better(ls["energy"], "energy")),
                ("Deprivation", None if ctx["imd_decile"] is None else f"decile {ctx['imd_decile']} of 10 "
                 f"(10 = least deprived)"),
            ]
            for label, s in items:
                self.text(M, y, 38, 5, label, 8.8, True, INK)
                self.fitted(M + 38, y, cw - 38, 5, s or "no data", 8.8, False, INK if s else SLATE)
                y += 5.6
            where = "this postcode's local area" if ctx["level"] == "postcode" else f"the {c['outward_code']} area"
            y = self.para(M, y + 0.5, cw, 3.8, f"Figures for {where}. Busy areas record more crime because of "
                          f"visitors.", 7.5, False, SLATE) + 3
        else:
            y = self.para(M, y, cw, 4.2, "No area figures are available for this postcode.", 8.5, False, SLATE) + 3
        for w in c["warnings"]:
            if y > 268:
                break
            y = self.para(M, y + 1, cw, 4, "Note: " + w, 8, False, AMBER)
        self.page1_end = y          # tests check that page 1 stays above the footer rule (284 mm)

    # -- page 2: checklist ----------------------------------------------------
    def page2(self):
        c, pdf, M, cw = self.c, self.pdf, self.M, self.cw
        y = self.page(2, "Before you sign: your rights in 2026")
        d = c["deposit"]
        self.box(y, 16)
        cells = [("Most you can be asked upfront", _money(d["max_rent_in_advance_gbp"]) + " rent"),
                 (f"Deposit cap ({d['cap_weeks']} weeks)", _money(d["max_deposit_gbp"])),
                 ("Holding deposit cap (1 week)", _money(d["max_holding_deposit_gbp"]))]
        w = cw / 3
        for i, (label, value) in enumerate(cells):
            self.text(M + 4 + i * w, y + 2.5, w - 6, 4, label, 7.5, False, SLATE)
            self.text(M + 4 + i * w, y + 7.5, w - 6, 6, value, 13, True, NAVY)
        y += 21
        src = c["source"]
        bsrc = c.get("borough_source") or src
        both = c["benchmark"]["level"] == "outward"
        notes = (f"Rent data: {src.get('source')}, published {src.get('release_date')}, {src.get('statistic')}. "
                 + (f"Borough averages: {bsrc.get('source')}, release of {bsrc.get('release_date')}. " if both else "")
                 + f"The law summary covers England, was written for {dt.date.today():%B %Y}, and is a plain-English "
                 f"guide, not legal advice. Check GOV.UK or Shelter for your own situation.")
        credit = " ".join(dict.fromkeys(x for x in (src.get("attribution"), bsrc.get("attribution"),
                                                     self.attribution) if x))
        notes_h = self.measure(cw, 3.3, notes, 6.6) + 0.8 + self.measure(cw, 2.9, credit, 5.4)
        foot_y = 282.5 - notes_h              # the notes block sits just above the page footer rule
        text_w, lh, size, gap = cw - 7, 3.8, 8.3, 2.0
        for item in c["checklist"]:
            h = 4.8 + self.measure(text_w, lh, item["text"], size) + gap
            if y + h > foot_y - 1.5:
                break
            pdf.set_draw_color(*SLATE)
            pdf.rect(M, y + 0.5, 3.6, 3.6)
            self.text(M + 7, y, 70, 5, item["topic"], 9.6, True, NAVY)
            planned = item["status"] == "planned"
            self.text(M, y, cw, 5, item["law"], 6.8, False, AMBER if planned else SLATE, "R")
            y = self.para(M + 7, y + 4.8, text_w, lh, item["text"], size, False, INK) + gap
        pdf.set_draw_color(*RULE)
        pdf.line(M, foot_y - 1.5, self.W - M, foot_y - 1.5)
        y = self.para(M, foot_y, cw, 3.3, notes, 6.6, False, SLATE)
        self.para(M, y + 0.8, cw, 2.9, credit, 5.4, False, SLATE)

    def render(self) -> bytes:
        self.page1()
        self.page2()
        return bytes(self.pdf.output())


def build_pdf(ctx: dict, attribution: str) -> bytes:
    return _TenantDoc(ctx, attribution).render()
