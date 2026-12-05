"""
scripts/ingest_rent_districts.py

Build a London rent baseline by postcode district (outward code) from official ONS open data.

Source (downloaded into data/raw_official/rents/, which is git-ignored):
  ONS user-requested data "Private rental market in London" (quarterly, rolling 12 months)   (OGL v3.0)
    Count of rents, mean, lower quartile, median and upper quartile of monthly private rents by
    postcode district and bedroom category (Room, Studio, One to Four or More Bedrooms). The rents are
    collected by Rent Officers from landlords and letting agents; they are achieved rents, not
    asking prices, and Housing Benefit claimants are excluded. The GLA London Rents Map uses this data.

Output (committed; about 100 KB):
  data/london_rent_snapshot_outward.csv
      outward_code, bedrooms (room, studio, 1, 2, 3, 4plus), sample_count, median_rent_pcm,
      mean_rent_pcm, p25_rent_pcm, p75_rent_pcm, period, low_sample
  data/london_rent_snapshot_borough.csv
      borough_code, borough_name, bedrooms, sample_count, median_rent_pcm, mean_rent_pcm, p25_rent_pcm,
      p75_rent_pcm, period, low_sample: the same release's borough table. The Rent Check uses it for a room
      or studio when the outward code has no figure of its own (same data and method, so no blending).
  data/london_rent_snapshot_meta.json   source, period, publication date, licence, caveats

Notes on the figures:
  - ONS has already aggregated the rents, so there is nothing to de-duplicate or trim here.
  - sample_count is rounded by ONS to the nearest 10. Statistics from fewer than five rents are
    suppressed in the source (".." / "-"); they are written as empty fields, never as 0.
  - low_sample = 1 when there is no usable median (suppressed, or no row for that district), so the
    app can fall back to the ONS borough average (data/london_rents.csv). Quartiles can be empty on
    their own when the median is published but the sample is thin.
  - ONS states that these statistics are NOT comparable with its Price Index of Private Rents (PIPR):
    same raw data, different sample and method. Do not mix the two without saying so.
  - Every district in the ONS file is kept, and every outward code of the area explorer gets all six
    rows even when ONS has none (empty, low_sample = 1).

Each quarter ONS publishes a new page; pass it with --page, or update DEFAULT_PAGE.

Usage (from the repository root, with the build environment):
    .venv-build/Scripts/python scripts/ingest_rent_districts.py                # download + build
    .venv-build/Scripts/python scripts/ingest_rent_districts.py --no-download
    .venv-build/Scripts/python scripts/ingest_rent_districts.py --page <ONS ad hoc page URL>
    .venv-build/Scripts/python scripts/ingest_rent_districts.py --xlsx path/to/file.xlsx
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_XLSX = ROOT / "data" / "raw_official" / "rents" / "london_rent_districts.xlsx"
SUMMARY_PARQUET = ROOT / "data" / "london_summary.parquet"
OUT_CSV = ROOT / "data" / "london_rent_snapshot_outward.csv"
OUT_META = ROOT / "data" / "london_rent_snapshot_meta.json"
OUT_BOROUGH = ROOT / "data" / "london_rent_snapshot_borough.csv"
BOROUGHS_CSV = ROOT / "data" / "london_boroughs.csv"

DEFAULT_PAGE = ("https://www.ons.gov.uk/economy/inflationandpriceindices/adhocs/"
                "3389privaterentalmarketinlondonapril2025tomarch2026")
UA = "Mozilla/5.0 (compatible; london-realestate-api data build)"

# ONS bedroom category -> the keys the Rent Check already uses (rent_check.RentCheckRequest.bedroom_type)
BEDROOMS = {"room": "room", "studio": "studio", "one bedroom": "1", "two bedrooms": "2",
            "three bedrooms": "3", "four or more bedrooms": "4plus"}
BED_ORDER = ["room", "studio", "1", "2", "3", "4plus"]
SUPPRESSED = {"", "..", ".", "-", "–", "x", "c", "z", "n/a", "na", "nan"}
EXPLORER_MIN_TX = 20                # same rule as web.EXPLORER_MIN_TX: outward codes shown in "Find an area"
LOW_SAMPLE_MIN = 10                 # ONS rounds counts to the nearest 10; under five rents are suppressed
RENT_RANGE = (200, 30_000)          # sanity range for a monthly rent statistic, GBP
OUTWARD_RE = re.compile(r"^[A-Z]{1,2}[0-9][A-Z0-9]?$")
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july",
                                      "august", "september", "october", "november", "december"], 1)}
FIELDS = ["outward_code", "bedrooms", "sample_count", "median_rent_pcm", "mean_rent_pcm",
          "p25_rent_pcm", "p75_rent_pcm", "period", "low_sample"]
BOROUGH_FIELDS = ["borough_code", "borough_name"] + FIELDS[1:]


def log(msg: str) -> None:
    print(f"[ingest_rent_districts] {msg}", flush=True)


def clean_int(v) -> int | None:
    """A source cell as a positive whole number, or None when suppressed, missing or not a number."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        x = float(v)
    else:
        s = str(v).strip().strip("[]").replace(",", "").replace("£", "").strip().lower()
        if s in SUPPRESSED:
            return None
        try:
            x = float(s)
        except ValueError:
            return None
    if x != x or x in (float("inf"), float("-inf")) or x <= 0:
        return None
    return int(round(x))


# ---------------------------------------------------------------------------
# download
# ---------------------------------------------------------------------------
def download(page: str, dest: Path) -> str:
    req = urllib.request.Request(page, headers={"User-Agent": UA})
    html = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "replace")
    links = re.findall(r'href="(/file\?uri=[^"]+\.xlsx)"', html)
    if not links:
        sys.exit(f"No .xlsx link found on {page}; pass --xlsx with a downloaded copy.")
    url = "https://www.ons.gov.uk" + links[0]
    log(f"downloading {url}")
    data = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=300).read()
    if not data.startswith(b"PK"):
        sys.exit("Downloaded file is not an xlsx workbook.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    log(f"saved {dest.relative_to(ROOT)} ({len(data) / 1024:.0f} KB)")
    return url


# ---------------------------------------------------------------------------
# parse
# ---------------------------------------------------------------------------
def parse_period(title: str) -> tuple[str, str]:
    """'... April 2025 to March 2026' -> ('2025-04', '2026-03')"""
    m = re.search(r"(\w+)\s+(\d{4})\s+to\s+(\w+)\s+(\d{4})", title)
    if not m or m.group(1).lower() not in MONTHS or m.group(3).lower() not in MONTHS:
        sys.exit(f"Could not read the period from the workbook title: {title!r}")
    return (f"{m.group(2)}-{MONTHS[m.group(1).lower()]:02d}", f"{m.group(4)}-{MONTHS[m.group(3).lower()]:02d}")


def _table(raw: dict, first_col: str, need: list[str], what: str):
    """The sheet whose header row starts with first_col, as a frame with the needed columns."""
    sheet = next((d for d in raw.values()
                  if (d.astype(str).apply(lambda r: r.str.strip().str.lower().eq(first_col).any(), axis=1)).any()),
                 None)
    if sheet is None:
        sys.exit(f"Workbook has no table with a '{first_col}' column.")
    hdr = int(sheet.index[sheet.iloc[:, 0].astype(str).str.strip().str.lower() == first_col][0])
    cols = [str(c).strip().lower() for c in sheet.iloc[hdr]]
    missing = [c for c in need if c not in cols]
    if missing:
        sys.exit(f"{what} table: missing columns {missing} (found {cols})")
    df = sheet.iloc[hdr + 1:].copy()
    df.columns = cols
    return df[need].dropna(how="all")


STAT_COLS = ["bedroom category", "count of rents", "mean", "lower quartile", "median", "upper quartile"]


def read_workbook(path: Path):
    import pandas as pd

    raw = pd.read_excel(path, sheet_name=None, header=None, dtype=object)
    cover = [str(v) for v in raw.get("Cover sheet", pd.DataFrame()).stack().tolist()]
    if not cover:
        sys.exit("Workbook has no 'Cover sheet'.")
    start, end = parse_period(cover[0])
    m = re.search(r"originally published (?:in|on|at[^,]*? on)\s+(\d{1,2} \w+ \d{4})", " ".join(cover))
    published = m.group(1) if m else None

    df = _table(raw, "postcode district", ["postcode district"] + STAT_COLS, "Postcode district")
    bdf = _table(raw, "borough", ["borough"] + STAT_COLS, "Borough")
    log(f"ONS workbook: period {start} to {end}, published {published or '?'}, {len(df):,} district rows, "
        f"{len(bdf):,} borough rows")
    return df, bdf, start, end, published


def _stats(rec: dict) -> dict:
    return {"sample_count": clean_int(rec["count of rents"]), "median_rent_pcm": clean_int(rec["median"]),
            "mean_rent_pcm": clean_int(rec["mean"]), "p25_rent_pcm": clean_int(rec["lower quartile"]),
            "p75_rent_pcm": clean_int(rec["upper quartile"])}


def _low(c: dict) -> int:
    return int(c["median_rent_pcm"] is None or (c["sample_count"] or 0) < LOW_SAMPLE_MIN)


def build_borough_rows(bdf, period: str) -> list[dict]:
    """Every London borough x six rent types, from the release's borough table; names matched to our codes."""
    codes = {r["borough_name"]: r["borough_code"]
             for r in csv.DictReader(BOROUGHS_CSV.open(encoding="utf-8", newline=""))}
    cells: dict[tuple[str, str], dict] = {}
    for rec in bdf.to_dict("records"):
        name, bed = str(rec["borough"]).strip(), BEDROOMS.get(str(rec["bedroom category"]).strip().lower())
        if name.lower() in ("nan", "none", "", "london"):
            continue
        if name not in codes:
            sys.exit(f"borough table: unknown borough name {name!r}")
        if bed is None:
            sys.exit(f"borough table: unknown bedroom category {rec['bedroom category']!r}")
        if (name, bed) in cells:
            sys.exit(f"borough table: duplicate row for {name} / {bed}")
        cells[(name, bed)] = _stats(rec)
    if {n for n, _ in cells} != set(codes):
        sys.exit(f"borough table: boroughs differ from ours: {sorted(set(codes) ^ {n for n, _ in cells})}")
    empty = dict.fromkeys(("sample_count", "median_rent_pcm", "mean_rent_pcm", "p25_rent_pcm", "p75_rent_pcm"))
    rows = []
    for name in sorted(codes, key=codes.get):
        for bed in BED_ORDER:
            c = cells.get((name, bed), empty)
            r = {"borough_code": codes[name], "borough_name": name, "bedrooms": bed, **c, "period": period,
                 "low_sample": _low(c)}
            lq, med, uq = r["p25_rent_pcm"], r["median_rent_pcm"], r["p75_rent_pcm"]
            for v in (lq, med, uq, r["mean_rent_pcm"]):
                if v is not None and not RENT_RANGE[0] <= v <= RENT_RANGE[1]:
                    sys.exit(f"borough table: {name} {bed} value {v} outside {RENT_RANGE}")
            if (lq is not None and med is not None and lq > med) or (uq is not None and med is not None and med > uq):
                sys.exit(f"borough table: {name} {bed} quartiles out of order {lq}, {med}, {uq}")
            rows.append(r)
    return rows


def explorer_codes() -> list[str]:
    import pyarrow.parquet as pq

    t = pq.read_table(SUMMARY_PARQUET, columns=["level", "key", "n_tx_3y"]).to_pydict()
    return sorted(k for lv, k, n in zip(t["level"], t["key"], t["n_tx_3y"])
                  if lv == "outward" and (n or 0) >= EXPLORER_MIN_TX)


def build_rows(df, period: str, explorer: list[str]) -> tuple[list[dict], dict]:
    cells: dict[tuple[str, str], dict] = {}
    skipped, unknown_beds = [], set()
    for rec in df.to_dict("records"):
        code = re.sub(r"\s+", "", str(rec["postcode district"]).upper())
        bed = BEDROOMS.get(str(rec["bedroom category"]).strip().lower())
        if not OUTWARD_RE.match(code):
            skipped.append(code)
            continue
        if bed is None:
            unknown_beds.add(str(rec["bedroom category"]))
            continue
        if (code, bed) in cells:
            sys.exit(f"duplicate row in the source for {code} / {bed}")
        cells[(code, bed)] = _stats(rec)
    if unknown_beds:
        sys.exit(f"unknown bedroom categories in the source: {sorted(unknown_beds)}")

    in_source = {c for c, _ in cells}
    empty = {"sample_count": None, "median_rent_pcm": None, "mean_rent_pcm": None,
             "p25_rent_pcm": None, "p75_rent_pcm": None}
    rows = []
    for code in sorted(in_source | set(explorer)):
        for bed in BED_ORDER:
            c = cells.get((code, bed), empty)
            rows.append({"outward_code": code, "bedrooms": bed, **c, "period": period, "low_sample": _low(c)})
    info = {"districts_in_source": len(in_source), "skipped_non_district_rows": sorted(set(skipped)),
            "explorer_missing_from_source": sorted(set(explorer) - in_source)}
    return rows, info


# ---------------------------------------------------------------------------
# validate + report
# ---------------------------------------------------------------------------
def validate(rows: list[dict], explorer: list[str]) -> dict:
    errors, warnings = [], []
    by_code: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_code.setdefault(r["outward_code"], {})[r["bedrooms"]] = r
    for code, beds in by_code.items():
        if list(beds) != BED_ORDER:
            errors.append(f"{code}: expected rows {BED_ORDER}, found {list(beds)}")
    for code in explorer:
        if code not in by_code:
            errors.append(f"explorer code {code} has no rows")
    for r in rows:
        tag = f"{r['outward_code']} {r['bedrooms']}"
        lq, med, uq, mean = r["p25_rent_pcm"], r["median_rent_pcm"], r["p75_rent_pcm"], r["mean_rent_pcm"]
        for name, v in (("median", med), ("mean", mean), ("p25", lq), ("p75", uq)):
            if v is not None and not RENT_RANGE[0] <= v <= RENT_RANGE[1]:
                errors.append(f"{tag}: {name} {v} outside {RENT_RANGE}")
        if lq is not None and med is not None and lq > med:
            errors.append(f"{tag}: p25 {lq} > median {med}")
        if uq is not None and med is not None and med > uq:
            errors.append(f"{tag}: median {med} > p75 {uq}")
        if r["low_sample"] == 0 and (med is None or r["sample_count"] is None):
            errors.append(f"{tag}: not flagged low_sample but has no median or count")
    for code, beds in by_code.items():      # rents usually rise with size; thin samples can break this
        seq = [(b, beds[b]["median_rent_pcm"]) for b in ("1", "2", "3", "4plus") if beds[b]["low_sample"] == 0]
        if any(a[1] > b[1] for a, b in zip(seq, seq[1:])):
            warnings.append(f"{code}: medians do not rise with bedrooms {seq}")
    if errors:
        sys.exit("validation failed:\n  " + "\n  ".join(errors[:40]))

    ex = set(explorer)
    stats = {"rows": len(rows), "districts": len(by_code), "explorer_codes": len(explorer),
             "non_monotonic_districts": len(warnings), "by_bedrooms": {}}
    for bed in BED_ORDER:
        sel = [r for r in rows if r["bedrooms"] == bed and r["outward_code"] in ex]
        usable = [r for r in sel if r["low_sample"] == 0]
        meds = sorted(r["median_rent_pcm"] for r in usable)
        stats["by_bedrooms"][bed] = {
            "usable": len(usable), "low_sample": len(sel) - len(usable),
            "with_quartiles": sum(1 for r in usable if r["p25_rent_pcm"] is not None and r["p75_rent_pcm"] is not None),
            "thin_count_10": sum(1 for r in usable if r["sample_count"] == 10),
            "median_min": meds[0] if meds else None, "median_mid": meds[len(meds) // 2] if meds else None,
            "median_max": meds[-1] if meds else None}
    stats["warnings"] = warnings
    return stats


def print_summary(stats: dict, info: dict, rows: list[dict], show: list[tuple[str, str]]) -> None:
    n_ex = stats["explorer_codes"]
    log(f"validation ok: {stats['rows']:,} rows = {stats['districts']} districts x {len(BED_ORDER)} rent types")
    log(f"explorer coverage: {n_ex - len(info['explorer_missing_from_source'])}/{n_ex} outward codes in the ONS "
        f"file; missing {info['explorer_missing_from_source'] or 'none'} (written empty, low_sample=1)")
    print(f"\n  For the {n_ex} explorer outward codes:")
    print(f"  {'bedrooms':9} {'usable':>6} {'low_sample':>10} {'with p25/p75':>12} {'count=10':>8}   median range (mid)")
    for bed, s in stats["by_bedrooms"].items():
        rng = (f"£{s['median_min']:,} to £{s['median_max']:,} (£{s['median_mid']:,})" if s["usable"] else "-")
        print(f"  {bed:9} {s['usable']:6d} {s['low_sample']:10d} {s['with_quartiles']:12d} {s['thin_count_10']:8d}   {rng}")
    if stats["warnings"]:
        print(f"\n  {len(stats['warnings'])} district(s) where the median does not rise with bedrooms (thin samples), e.g.:")
        for w in stats["warnings"][:3]:
            print("   ", w)
    print("\n  Sample rows:")
    print("  " + ",".join(FIELDS))
    for code, bed in show:
        for r in rows:
            if r["outward_code"] == code and r["bedrooms"] == bed:
                print("  " + ",".join("" if r[k] is None else str(r[k]) for k in FIELDS))
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--page", default=DEFAULT_PAGE, help="ONS ad hoc page of the release to use")
    ap.add_argument("--no-download", action="store_true", help="use the workbook already on disk")
    ap.add_argument("--xlsx", type=Path, help="path to a downloaded workbook (skips the download)")
    args = ap.parse_args()

    xlsx, file_url = args.xlsx or RAW_XLSX, None
    if not args.xlsx and not args.no_download:
        file_url = download(args.page, RAW_XLSX)
    if not xlsx.exists():
        sys.exit(f"{xlsx} not found; run without --no-download or pass --xlsx.")

    df, bdf, start, end, published = read_workbook(xlsx)
    period = f"{start} to {end}"
    explorer = explorer_codes()
    rows, info = build_rows(df, period, explorer)
    stats = validate(rows, explorer)
    brows = build_borough_rows(bdf, period)

    with OUT_CSV.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: "" if r[k] is None else r[k] for k in FIELDS})
    with OUT_BOROUGH.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=BOROUGH_FIELDS, lineterminator="\n")
        w.writeheader()
        for r in brows:
            w.writerow({k: "" if r[k] is None else r[k] for k in BOROUGH_FIELDS})
    meta = {
        "source": "ONS user-requested data: Private rental market in London",
        "source_page": args.page, "source_file": file_url,
        "period_start": start, "period_end": end, "published": published,
        "built": dt.date.today().isoformat(),
        "geography": "postcode district (outward code)",
        "bedrooms": BED_ORDER,
        "statistics": "count of rents (rounded to 10), mean, lower quartile, median, upper quartile; GBP per month",
        "low_sample_rule": f"no published median, or count below {LOW_SAMPLE_MIN}",
        "caveats": [
            "Achieved rents collected by Rent Officers from landlords and letting agents; not asking prices.",
            "Housing Benefit claimants are not included in the sample.",
            "Not comparable with the ONS Price Index of Private Rents (different sample and method).",
            "No adjustment for the mix or quality of homes; not suitable for trend analysis.",
        ],
        "licence": "Open Government Licence v3.0",
        "attribution": "Source: Office for National Statistics licensed under the Open Government Licence v3.0. "
                       "Contains Valuation Office Agency data.",
        "coverage": {"districts": stats["districts"], "explorer_codes": stats["explorer_codes"],
                     "explorer_missing_from_source": info["explorer_missing_from_source"],
                     "by_bedrooms": stats["by_bedrooms"],
                     "boroughs_usable": {bed: sum(1 for r in brows if r["bedrooms"] == bed and r["low_sample"] == 0)
                                         for bed in BED_ORDER}},
    }
    OUT_META.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for p in (OUT_CSV, OUT_BOROUGH, OUT_META):
        log(f"wrote {p.relative_to(ROOT)} ({p.stat().st_size / 1024:.0f} KB)")
    print_summary(stats, info, rows, [("E3", "room"), ("E3", "studio"), ("E3", "1"), ("E3", "2"),
                                      ("E14", "room"), ("E14", "studio"), ("E14", "1"), ("E14", "2"),
                                      ("E22", "1")])


if __name__ == "__main__":
    main()
