"""
scripts/ingest_rents.py

Build the small rent reference files used by the London Rent Check from official ONS open data.

Sources (downloaded into data/raw_official/, which is git-ignored):
  - ONS Price Index of Private Rents (PIPR), UK: monthly price statistics (xlsx)        (OGL v3.0)
      Average (mean) monthly private rent by local authority, overall and by bedrooms
      (1, 2, 3, 4+). PIPR publishes no quartiles and no room / studio split.
  - ONS Postcode Directory (ONSPD), already used by build_from_official_uk_data.py     (OGL v3.0)
      Postcode -> local authority (London borough) and borough centroids.

Outputs (committed; a few hundred KB in total, read by the API without pandas):
  data/london_rents.csv                 borough_code, borough_name, bedrooms, mean_rent_gbp,
                                        annual_change_pct, period          (33 boroughs x 5 rows)
  data/london_boroughs.csv              borough_code, borough_name, lat, long, n_postcodes, has_rent
  data/london_postcode_borough.parquet  key, level ("postcode" | "outward"), borough_code, share
                                        (an outward code maps to the borough holding most of its
                                        live postcodes; share = that borough's share of them)
  data/london_rents_meta.json           source, release date, period, licence and attribution

Suppressed or missing PIPR cells ([x], [c], [z], "..", "-", blanks, zero or negative values) are
written as empty fields, never as 0, so the API reports "no rent data" instead of a false benchmark.

Usage (from the repository root, with the build environment):
    .venv-build/Scripts/python scripts/ingest_rents.py              # download latest PIPR + build
    .venv-build/Scripts/python scripts/ingest_rents.py --no-download
    .venv-build/Scripts/python scripts/ingest_rents.py --xlsx path/to/pipr.xlsx
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw_official"
PIPR_DIR = RAW / "rents"
PIPR_XLSX = PIPR_DIR / "pipr_latest.xlsx"
ONSPD_ZIP = RAW / "onspd" / "ONSPD_NOV_2026.zip"

OUT_RENTS = ROOT / "data" / "london_rents.csv"
OUT_BOROUGHS = ROOT / "data" / "london_boroughs.csv"
OUT_LOOKUP = ROOT / "data" / "london_postcode_borough.parquet"
OUT_META = ROOT / "data" / "london_rents_meta.json"

PIPR_PAGE = ("https://www.ons.gov.uk/economy/inflationandpriceindices/datasets/"
             "priceindexofprivaterentsukmonthlypricestatistics")
LONDON_RGN = "E12000007"
N_BOROUGHS = 33                       # 32 London boroughs + the City of London
MIN_BOROUGHS_WITH_RENT = 30           # PIPR currently omits the City of London
RENT_RANGE = (300, 20_000)            # sanity range for a borough-average monthly rent, GBP

# PIPR column suffix -> our bedrooms key. "any" = all property sizes.
BEDROOMS = {"": "any", " one bed": "1", " two bed": "2", " three bed": "3", " four or more bed": "4plus"}
SUPPRESSED = {"", "..", ".", "-", "–", "x", "c", "z", "u", "low", "n/a", "na"}

UA = "Mozilla/5.0 (compatible; london-realestate-api data build)"


def log(msg: str) -> None:
    print(f"[ingest_rents] {msg}", flush=True)


def clean_number(v) -> float | None:
    """A PIPR cell as a positive number, or None when it is suppressed, missing or not a number."""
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
    if x != x or x in (float("inf"), float("-inf")):
        return None
    return x


def clean_rent(v) -> int | None:
    x = clean_number(v)
    return None if x is None or x <= 0 else int(round(x))


def clean_change(v) -> float | None:
    x = clean_number(v)
    return None if x is None else round(x, 1)


def compact_pc(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(s).upper())


# ---------------------------------------------------------------------------
# download
# ---------------------------------------------------------------------------
def latest_pipr_url() -> str:
    req = urllib.request.Request(PIPR_PAGE, headers={"User-Agent": UA})
    html = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "replace")
    links = re.findall(r'href="(/file\?uri=[^"]+\.xlsx)"', html)
    if not links:
        sys.exit(f"No .xlsx link found on {PIPR_PAGE}; pass --xlsx with a downloaded copy.")
    return "https://www.ons.gov.uk" + links[0]       # the page lists the latest release first


def download_pipr(dest: Path) -> None:
    url = latest_pipr_url()
    log(f"downloading {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    data = urllib.request.urlopen(req, timeout=300).read()
    if not data.startswith(b"PK"):
        sys.exit("Downloaded PIPR file is not an xlsx workbook.")
    dest.write_bytes(data)
    log(f"saved {dest} ({len(data) / 1024**2:.1f} MB)")


# ---------------------------------------------------------------------------
# PIPR
# ---------------------------------------------------------------------------
def read_pipr(path: Path):
    import pandas as pd

    raw = pd.read_excel(path, sheet_name=None, header=None, dtype=object)
    cover = " ".join(str(v) for v in raw.get("Cover sheet", pd.DataFrame()).stack().tolist())
    m = re.search(r"originally published at [^ ]+ on (\d{1,2} \w+ \d{4})", cover)
    release = m.group(1) if m else None

    sheet = next((n for n, d in raw.items() if (d.iloc[:, 0].astype(str) == "Time period").any()), None)
    if sheet is None:
        sys.exit("PIPR workbook: no sheet with a 'Time period' header row.")
    d = raw[sheet]
    hdr = int(d.index[d.iloc[:, 0].astype(str) == "Time period"][0])
    df = d.iloc[hdr + 1:].copy()
    df.columns = [str(c).strip() for c in d.iloc[hdr]]
    need = ["Time period", "Area code", "Area name"]
    for suffix in BEDROOMS:
        need += [f"Rental price{suffix}", f"Annual change{suffix}"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        sys.exit(f"PIPR workbook: missing columns {missing}")
    df = df[need]
    df["Time period"] = pd.to_datetime(df["Time period"], errors="coerce")
    df = df[df["Area code"].astype(str).str.match(r"^E09\d{6}$") & df["Time period"].notna()]
    if df.empty:
        sys.exit("PIPR workbook: no London borough rows (E09...).")
    period = df["Time period"].max()
    latest = df[df["Time period"] == period]
    log(f"PIPR release {release or '?'}: {latest['Area code'].nunique()} London boroughs for "
        f"{period:%B %Y}")
    return latest, period.strftime("%Y-%m"), release


# ---------------------------------------------------------------------------
# ONSPD
# ---------------------------------------------------------------------------
def read_onspd(path: Path):
    import pandas as pd

    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if re.fullmatch(r"Data/ONSPD_[A-Z]{3}_\d{4}_UK\.csv", n))
        with z.open(name) as fh:
            header = pd.read_csv(fh, nrows=0).columns.tolist()
        pick = {c: next(h for h in header if re.fullmatch(p, h)) for c, p in {
            "pcds": r"pcds", "doterm": r"doterm", "rgn": r"rgn\d\dcd", "lad": r"lad\d\dcd",
            "lat": r"lat", "long": r"long"}.items()}
        with z.open(name) as fh:
            df = pd.read_csv(fh, usecols=list(pick.values()), dtype="string")
    df = df.rename(columns={v: k for k, v in pick.items()})
    df = df[(df["rgn"] == LONDON_RGN) & df["lad"].str.startswith("E09", na=False)].copy()
    df["postcode"] = df["pcds"].map(compact_pc)
    df["outward"] = df["postcode"].str[:-3]
    df["live"] = df["doterm"].isna()
    for c in ("lat", "long"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.loc[(df["lat"] > 90) | (df["lat"] < 49), ["lat", "long"]] = float("nan")
    log(f"ONSPD: {len(df):,} London postcodes ({int(df['live'].sum()):,} live), "
        f"{df['lad'].nunique()} boroughs")
    return df


def build_lookup(pc):
    """postcode rows for every (live or terminated) postcode; outward rows by live-postcode majority."""
    import pandas as pd

    rows = pc[["postcode", "lad"]].rename(columns={"postcode": "key", "lad": "borough_code"})
    rows = rows.drop_duplicates("key").assign(level="postcode", share=1.0)
    live = pc[pc["live"]]
    counts = live.groupby(["outward", "lad"]).size().rename("n").reset_index()
    tot = counts.groupby("outward")["n"].transform("sum")
    counts["share"] = counts["n"] / tot
    top = counts.sort_values(["outward", "n", "lad"], ascending=[True, False, True]).drop_duplicates("outward")
    ow = top.rename(columns={"outward": "key", "lad": "borough_code"})[["key", "borough_code", "share"]]
    ow = ow.assign(level="outward", share=ow["share"].round(3))
    out = pd.concat([rows, ow], ignore_index=True)[["key", "level", "borough_code", "share"]]
    split = int((ow["share"] < 0.8).sum())
    log(f"lookup: {len(rows):,} postcodes, {len(ow):,} outward codes ({split} split across boroughs, "
        f"majority < 80%)")
    return out.sort_values(["level", "key"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# outputs
# ---------------------------------------------------------------------------
def validate(rent_rows: list[dict], borough_rows: list[dict]) -> None:
    errors = []
    if len(borough_rows) != N_BOROUGHS:
        errors.append(f"expected {N_BOROUGHS} boroughs, found {len(borough_rows)}")
    any_ = {r["borough_code"]: r["mean_rent_gbp"] for r in rent_rows if r["bedrooms"] == "any"}
    n_with = sum(v is not None for v in any_.values())
    if n_with < MIN_BOROUGHS_WITH_RENT:
        errors.append(f"only {n_with} boroughs have an overall rent (need {MIN_BOROUGHS_WITH_RENT})")
    for r in rent_rows:
        v = r["mean_rent_gbp"]
        if v is not None and not RENT_RANGE[0] <= v <= RENT_RANGE[1]:
            errors.append(f"{r['borough_name']} {r['bedrooms']}: rent {v} outside {RENT_RANGE}")
    by = {}
    for r in rent_rows:
        by.setdefault(r["borough_code"], {})[r["bedrooms"]] = r["mean_rent_gbp"]
    for code, b in by.items():
        seq = [b.get(k) for k in ("1", "2", "3", "4plus")]
        seq = [x for x in seq if x is not None]
        if seq != sorted(seq):
            log(f"warning: {code} rents do not rise with bedrooms: {seq}")
    if errors:
        sys.exit("validation failed:\n  " + "\n  ".join(errors))
    log(f"validation ok: {n_with}/{len(borough_rows)} boroughs with rent data")


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: "" if r.get(k) is None else r[k] for k in fields})


def build(xlsx: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    latest, period, release = read_pipr(xlsx)
    pc = read_onspd(ONSPD_ZIP)

    names = dict(zip(latest["Area code"], latest["Area name"].astype(str).str.strip()))
    names.setdefault("E09000001", "City of London")
    live = pc[pc["live"]]
    cent = live.groupby("lad")[["lat", "long"]].mean()
    n_pc = live.groupby("lad").size()
    codes = sorted(pc["lad"].unique())
    missing_names = [c for c in codes if c not in names]
    if missing_names:
        sys.exit(f"no borough name for {missing_names}")

    by_code = {r["Area code"]: r for r in latest.to_dict("records")}
    rent_rows, borough_rows = [], []
    for code in codes:
        rec = by_code.get(code, {})
        for suffix, key in BEDROOMS.items():
            rent_rows.append({
                "borough_code": code, "borough_name": names[code], "bedrooms": key,
                "mean_rent_gbp": clean_rent(rec.get(f"Rental price{suffix}")),
                "annual_change_pct": clean_change(rec.get(f"Annual change{suffix}")),
                "period": period})
        has = any(r["mean_rent_gbp"] is not None for r in rent_rows[-len(BEDROOMS):])
        borough_rows.append({"borough_code": code, "borough_name": names[code],
                             "lat": round(float(cent.loc[code, "lat"]), 5),
                             "long": round(float(cent.loc[code, "long"]), 5),
                             "n_postcodes": int(n_pc.get(code, 0)), "has_rent": int(has)})
        if not has:
            log(f"note: no PIPR rent for {names[code]} ({code})")
    validate(rent_rows, borough_rows)

    write_csv(OUT_RENTS, rent_rows, ["borough_code", "borough_name", "bedrooms", "mean_rent_gbp",
                                     "annual_change_pct", "period"])
    write_csv(OUT_BOROUGHS, borough_rows, ["borough_code", "borough_name", "lat", "long",
                                           "n_postcodes", "has_rent"])

    meta = {
        "source": "ONS Price Index of Private Rents (PIPR), UK: monthly price statistics",
        "source_url": PIPR_PAGE,
        "release_date": release,
        "period": period,
        "statistic": "average (mean) monthly private rent, new and existing tenancies",
        "bedrooms": list(BEDROOMS.values()),
        "lookup_source": f"ONS Postcode Directory ({ONSPD_ZIP.stem.replace('ONSPD_', '')})",
        "licence": "Open Government Licence v3.0",
        "attribution": "Source: Office for National Statistics licensed under the Open Government "
                       "Licence v3.0. Contains OS data © Crown copyright and database right; contains "
                       "Royal Mail data © Royal Mail copyright and database right.",
    }
    OUT_META.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    lookup = build_lookup(pc)
    tbl = pa.Table.from_pandas(lookup, preserve_index=False, schema=pa.schema([
        ("key", pa.string()), ("level", pa.dictionary(pa.int8(), pa.string())),
        ("borough_code", pa.dictionary(pa.int8(), pa.string())), ("share", pa.float32())]))
    tbl = tbl.replace_schema_metadata({"source": json.dumps({k: meta[k] for k in ("lookup_source", "licence")})})
    pq.write_table(tbl, OUT_LOOKUP, compression="zstd", compression_level=9)
    for p in (OUT_RENTS, OUT_BOROUGHS, OUT_LOOKUP, OUT_META):
        log(f"wrote {p.relative_to(ROOT)} ({p.stat().st_size / 1024:.0f} KB)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-download", action="store_true", help="use the PIPR workbook already on disk")
    ap.add_argument("--xlsx", type=Path, help="path to a PIPR workbook (skips the download)")
    args = ap.parse_args()
    xlsx = args.xlsx or PIPR_XLSX
    if not args.xlsx and not args.no_download:
        download_pipr(PIPR_XLSX)
    if not xlsx.exists():
        sys.exit(f"{xlsx} not found; run without --no-download or pass --xlsx.")
    if not ONSPD_ZIP.exists():
        sys.exit(f"{ONSPD_ZIP} not found; run scripts/build_from_official_uk_data.py first to download it.")
    build(xlsx)


if __name__ == "__main__":
    main()
