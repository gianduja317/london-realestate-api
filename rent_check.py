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

import offer_pack
from offer_pack import AMBER, GREY, INK, LIGHT, NAVY, RULE, SLATE, TEAL, _g, _haversine_km

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

PRODUCT_NAME = "London Tenant Check Pack"
DISCLAIMER = ("For informational purposes only. Borough averages are not a valuation of an individual "
              "home, and this is not legal or financial advice.")

BEDROOM_LABEL = {"room": "room in a shared home", "studio": "studio", "1": "1-bed", "2": "2-bed",
                 "3": "3-bed", "4plus": "4+ bed"}
BENCH_KEYS = ("1", "2", "3", "4plus")            # what ONS publishes by size
REFERENCE_FOR = {"room": "1", "studio": "1"}     # nearest published size, shown for reference only
WEEKS_PER_YEAR, MONTHS_PER_YEAR = 52, 12

AROUND_PCT = 10.0             # within +/-10% of the borough average = "around average"
WELL_ABOVE_PCT = 25.0
NEARBY_MAX_KM = 10.0
NEARBY_MAX = 3
WEEKLY_SUSPECT_RATIO = 0.45   # a "monthly" rent below 45% of the like-for-like average is probably weekly
WEEKLY_SUSPECT_FLOOR = 350.0  # room / studio (no like-for-like average): below this a month is probably weekly
MONTHLY_RENT_RANGE = (100.0, 50_000.0)
DEPOSIT_HIGH_RENT = 50_000    # Tenant Fees Act 2019: 6-week cap when annual rent is £50,000 or more
EPC_C_MIN_SCORE = offer_pack.EPC_C_MIN_SCORE
YIELD_HOME_M2 = 70            # "a 2-bed flat" on the free page
YIELD_BEDROOMS = "2"

VERDICT_LABEL = {
    "below": "Below the borough average",
    "around": "Around the borough average",
    "above": "Above the borough average",
    "well_above": "Well above the borough average",
}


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

    def load(self, data_dir: Path = DATA_DIR) -> None:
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
                "postcodes_mapped": int(len(self._pc_keys))}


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

    like_for_like = bedroom in BENCH_KEYS
    basis = bedroom if like_for_like else REFERENCE_FOR[bedroom]
    basis_mean = rs.mean(code, basis)
    basis_row = rs.rents.get(code, {}).get(basis) or {}
    warnings: List[str] = []

    bench: Dict[str, Any] = {
        "available": False, "reason": None, "statistic": "average (mean) monthly rent",
        "basis_bedrooms": basis, "basis_label": BEDROOM_LABEL[basis], "like_for_like": like_for_like,
        "mean_rent_gbp": None if basis_mean is None else int(basis_mean),
        "annual_change_pct": basis_row.get("annual_change_pct"),
        "difference_gbp": None, "difference_pct": None, "verdict": None, "verdict_label": None,
        "period": rs.meta.get("period"), "period_label": rs.period_label(),
        "borough_rents": {k: (None if rs.mean(code, k) is None else int(rs.mean(code, k)))
                          for k in ("any",) + BENCH_KEYS},
    }
    if basis_mean is None:
        bench["reason"] = (f"Insufficient official sample: ONS does not publish an average rent for "
                           f"{borough['name']}" + (f" {BEDROOM_LABEL[basis]} homes." if rs.mean(code, "any") else "."))
    elif not like_for_like:
        bench["reason"] = (f"ONS publishes borough averages for 1 to 4+ bedroom homes only, not for a "
                           f"{BEDROOM_LABEL[bedroom]}. The 1-bed average is shown for reference.")
        if monthly > basis_mean:
            warnings.append(f"This {BEDROOM_LABEL[bedroom]} costs more than the average 1-bed home in "
                            f"{borough['name']} ({_money(basis_mean)} a month).")
    else:
        diff = monthly - basis_mean
        pct = 100.0 * diff / basis_mean
        verdict = ("below" if pct < -AROUND_PCT else "around" if pct <= AROUND_PCT
                   else "above" if pct <= WELL_ABOVE_PCT else "well_above")
        bench.update({"available": True, "difference_gbp": int(round(diff)), "difference_pct": round(pct, 1),
                      "verdict": verdict, "verdict_label": VERDICT_LABEL[verdict]})
    suspect = (monthly < WEEKLY_SUSPECT_RATIO * basis_mean if like_for_like and basis_mean is not None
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
        "input": {"rent": round(float(inp["rent"]), 2), "rent_period": period,
                  "monthly_rent_gbp": int(round(monthly)), "weekly_rent_gbp": int(round(weekly)),
                  "bedroom_type": bedroom, "bedroom_label": BEDROOM_LABEL[bedroom]},
        "benchmark": bench,
        "context": ctx,
        "cheaper_boroughs": _nearby(rs, code, basis, basis_mean, monthly, lat, lon),
        "deposit": {"cap_weeks": cap_weeks, "max_deposit_gbp": int(round(weekly * cap_weeks)),
                    "max_holding_deposit_gbp": int(round(weekly)), "max_rent_in_advance_gbp": int(round(monthly))},
        "checklist": _checklist(monthly, ctx, borough["name"]),
        "warnings": warnings,
        "source": {k: rs.meta.get(k) for k in ("source", "source_url", "release_date", "period", "statistic",
                                               "licence", "attribution")},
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
                   "epc_efficiency": ("epc_current_eff_mean", 1)}
_borough_cache: Dict[str, Any] = {"key": None, "rows": [], "excluded": []}


def borough_rows(store, rs: Optional[RentStore] = None) -> tuple:
    """(rows, excluded): one row per borough that has an ONS rent, plus the boroughs left out.

    Transport, crime and EPC are simple (unweighted) means over the borough's unit postcodes in the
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
        self.text(M, 13.5, self.cw, 5, "Official UK government open data · borough averages", 8, False, pale)
        self.text(M, 6, self.cw, 6, f"{c['postcode']} · {c['input']['bedroom_label']}", 11, True, white, "R")
        self.text(M, 13.5, self.cw, 5, f"Generated {dt.date.today():%d %B %Y} · rents for "
                  f"{c['benchmark']['period_label']}", 8, False, pale, "R")
        self.text(M, 28, self.cw, 8, f"{n}  {title}", 16, True, NAVY)
        pdf.set_draw_color(*RULE)
        pdf.line(M, 284, self.W - M, 284)
        self.para(M, 285, self.cw - 24, 3.3, DISCLAIMER, 6.6, False, SLATE)
        self.text(M, 285, self.cw, 3.3, f"Page {n} of {self.N_PAGES}", 6.6, False, SLATE, "R")
        return 39.0

    def box(self, y, h, fill=LIGHT):
        self.pdf.set_fill_color(*fill)
        self.pdf.rect(self.M, y, self.cw, h, style="F")

    # -- page 1: the rent ---------------------------------------------------
    def page1(self):
        c, pdf, M, cw = self.c, self.pdf, self.M, self.cw
        b, inp, bor = c["benchmark"], c["input"], c["borough"]
        y = self.page(1, "Is this rent fair?")

        # headline
        self.box(y, 31)
        colour = VERDICT_COLOUR.get(b["verdict"], SLATE)
        pdf.set_fill_color(*colour)
        pdf.rect(M, y, 1.6, 31, style="F")
        head = b["verdict_label"] or "No like-for-like official average"
        self.text(M + 5, y + 3, cw - 10, 6, head, 15, True, colour)
        rent_line = f"Your rent: {_money(inp['monthly_rent_gbp'])} a month"
        if inp["rent_period"] == "pw":
            rent_line += f" ({_money(inp['rent'])} a week × 52 ÷ 12)"
        self.text(M + 5, y + 11, cw - 10, 5, rent_line, 10.5, True, INK)
        if b["available"]:
            d = b["difference_gbp"]
            line = (f"{bor['name']} average for a {b['basis_label']} home: {_money(b['mean_rent_gbp'])} a month. "
                    f"Yours is {_money(abs(d))} ({abs(b['difference_pct']):.0f}%) "
                    f"{'above' if d > 0 else 'below'} that.")
        else:
            line = b["reason"] or ""
        self.para(M + 5, y + 17.5, cw - 10, 4.3, line, 9, False, INK)
        y += 36

        basis = "exact postcode" if bor["match"] == "postcode" else f"most of {c['outward_code']} is in this borough"
        y = self.para(M, y, cw, 4, f"Borough: {bor['name']} ({basis}). An average covers every home of that size "
                      f"in the borough, new lets and existing tenancies, so a newly advertised or better-located "
                      f"home often costs more.", 8, False, SLATE) + 4

        # borough rents by size
        y = self.h2(y, f"Average monthly rents in {bor['name']}")
        rows = [(k, b["borough_rents"].get(k)) for k in BENCH_KEYS]
        top = max([v for _, v in rows if v] + [inp["monthly_rent_gbp"]]) * 1.08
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
            if mine:
                x = bar_x + bar_w * min(inp["monthly_rent_gbp"], top) / top
                pdf.set_draw_color(*AMBER)
                pdf.set_line_width(0.7)
                pdf.line(x, y - 0.4, x, y + 6.4)
                pdf.set_line_width(0.2)
            y += 7.2
        y = self.para(M, y + 0.5, cw, 3.8, "Orange line = your rent." + (
            "" if b["like_for_like"] else f" ONS does not publish {inp['bedroom_label']} averages, so it is "
            f"drawn on the 1-bed row for reference only."), 7.5, False, SLATE) + 5

        # cheaper boroughs
        near = c["cheaper_boroughs"]
        y = self.h2(y, f"Nearby boroughs with a lower average ({BEDROOM_LABEL[near['basis_bedrooms']]})")
        if near["boroughs"]:
            versus = "the " + bor["name"] + " average" if near["saving_basis"] == "borough_average" else "your rent"
            for r in near["boroughs"]:
                self.text(M, y, 70, 5.5, r["borough_name"], 9.5, True, INK)
                self.text(M + 70, y, 30, 5.5, f"{r['distance_km']:.1f} km away", 8.5, False, SLATE)
                self.text(M + 100, y, 40, 5.5, f"{_money(r['mean_rent_gbp'])} a month", 9.5, False, INK)
                self.text(M, y, cw, 5.5, f"{_money(r['saving_per_month_gbp'])} less", 9.5, True, (21, 128, 61), "R")
                y += 6.2
            y = self.para(M, y + 0.5, cw, 3.8, f"Within {near['max_km']:.0f} km, compared with {versus}. Averages "
                          f"differ partly because the homes differ, so treat this as where to look, not a "
                          f"guaranteed saving.", 7.5, False, SLATE) + 5
        else:
            y = self.para(M, y, cw, 4.2, f"No borough within {near['max_km']:.0f} km has a lower published "
                          f"average for this size.", 8.5, False, SLATE) + 5

        # area context
        ctx = c["context"]
        y = self.h2(y, "Living here")
        if ctx:
            ls = ctx["london_scores"]

            def better(v, what):
                return "" if v is None else f" · better than {v}% of London postcodes for {what}"
            items = [
                ("Public transport", None if ctx["ptal"] is None else f"TfL score {ctx['ptal']:.1f} of 6.5"
                 + better(ls["transport"], "transport")),
                ("Recorded crime", None if ctx["crime_per_year"] is None else f"{ctx['crime_per_year']:,.0f} a year "
                 f"nearby" + better(ls["safety"], "safety")),
                ("Energy efficiency", None if ctx["epc_efficiency"] is None else f"average EPC score "
                 f"{ctx['epc_efficiency']:.0f} of 100 (69+ is about a C)" + better(ls["energy"], "energy")),
                ("Deprivation", None if ctx["imd_decile"] is None else f"decile {ctx['imd_decile']} of 10 "
                 f"(10 = least deprived)"),
            ]
            for label, s in items:
                self.text(M, y, 38, 5, label, 8.8, True, INK)
                self.text(M + 38, y, cw - 38, 5, s or "no data", 8.8, False, INK if s else SLATE)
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
        notes = (f"Rent data: {src.get('source')}, release of {src.get('release_date')}, {src.get('statistic')}. "
                 f"The law summary covers England, was written for {dt.date.today():%B %Y}, and is a plain-English "
                 f"guide, not legal advice. Check GOV.UK or Shelter for your own situation.")
        credit = f"{src.get('attribution') or ''} {self.attribution}".strip()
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
