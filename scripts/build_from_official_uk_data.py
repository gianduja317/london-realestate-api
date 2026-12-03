"""
scripts/build_from_official_uk_data.py

Rebuild data/london_summary.parquet from official UK government open data.

Sources (downloaded into data/raw_official/, which is git-ignored):
  - HM Land Registry Price Paid Data, yearly files pp-2019.csv .. pp-<latest>.csv  (OGL v3.0)
  - ONS Postcode Directory (ONSPD)                                                 (OGL v3.0 + Royal Mail / OS attribution)
  - MHCLG English Indices of Deprivation 2025, File 7 (LSOA 2021)                   (OGL v3.0)
  - DEFRA Pollution Climate Mapping (PCM) background annual mean PM2.5, 1 km grid     (OGL v3.0)
  - TfL Public Transport Accessibility Levels 2015, 100 m grid (London Datastore)    (OGL v2.0)
  - data.police.uk street-level crime, Metropolitan + City of London Police          (OGL v3.0)
  - MHCLG Energy Performance of Buildings Data, domestic EPC certificates            (OGL v3.0 for non-address fields)
      The EPC bulk download requires a (free) GOV.UK One Login account, so it is NOT fetched
      automatically: download the domestic certificates CSV(s) and place the zip(s) or CSV(s)
      anywhere under data/raw_official/epc/.

Output schema is identical to the one main.py / scoring.py expect (level, key, outward,
n_tx_total, n_tx_3y, priceper_*, cagr_5y_pct, epc_*, pm25_mean, crime_total_mean, ...).
Build metadata is embedded in the Parquet file's schema metadata under the key "build_info".

Usage (from the repository root):
    python -m venv .venv-build
    .venv-build/Scripts/pip install -r requirements-build.txt
    .venv-build/Scripts/python scripts/build_from_official_uk_data.py            # download + build
    .venv-build/Scripts/python scripts/build_from_official_uk_data.py --no-download

The script is idempotent: files already present in data/raw_official/ are not downloaded again
(pass --refresh to re-download), and the output is fully determined by the input files.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import io
import json
import os
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw_official"
OUT_PARQUET = ROOT / "data" / "london_summary.parquet"

FIRST_YEAR = 2019
LAST_YEAR = 2026
LONDON_RGN = "E12000007"
PRICEPER_TRIM = (0.001, 0.999)
MAX_PTAL_DIST_M = 150.0    # PTAL grid spacing is 100 m
MAX_PM25_DIST_M = 1500.0   # PCM grid spacing is 1 km

LR_BASE = "http://prod.publicdata.landregistry.gov.uk.s3-website-eu-west-1.amazonaws.com"
ONSPD_ITEM = "c30935856807445cb57da840abf54b29"  # ONS Postcode Directory (November 2026), ONS Open Geography Portal

OGL3 = "Open Government Licence v3.0"
OGL2 = "Open Government Licence v2.0"

# (relative path, url, publisher, dataset, licence, reference period)
DOWNLOADS = [
    *[(f"land_registry/pp-{y}.csv", f"{LR_BASE}/pp-{y}.csv", "HM Land Registry",
       f"Price Paid Data {y}", OGL3, str(y)) for y in range(FIRST_YEAR, LAST_YEAR + 1)],
    ("onspd/ONSPD_NOV_2026.zip",
     f"https://www.arcgis.com/sharing/rest/content/items/{ONSPD_ITEM}/data",
     "Office for National Statistics", "ONS Postcode Directory (November 2026)", OGL3, "2026-11"),
    ("imd/File_7_IoD2025_All_Ranks_Scores_Deciles_Population_Denominators.csv",
     "https://assets.publishing.service.gov.uk/media/691ded56d140bbbaa59a2a7d/"
     "File_7_IoD2025_All_Ranks_Scores_Deciles_Population_Denominators.csv",
     "Ministry of Housing, Communities and Local Government", "English Indices of Deprivation 2025 (File 7)",
     OGL3, "2025"),
    ("pm25/mappm252024g.csv", "https://uk-air.defra.gov.uk/datastore/pcm/mappm252024g.csv",
     "Department for Environment, Food & Rural Affairs (UK-AIR)",
     "Pollution Climate Mapping background annual mean PM2.5, 1 km grid", OGL3, "2024"),
    ("ptal/2015_PTALs_Grid_Values.zip",
     "https://data.london.gov.uk/download/24rz6/514d2847-94a8-4b9d-8a70-fdded01719a0/2015%20%20PTALs%20Grid%20Values.zip",
     "Transport for London (London Datastore)", "Public Transport Accessibility Levels, 100 m grid", OGL2, "2015"),
    ("police/latest.zip", "https://data.police.uk/data/archive/latest.zip",
     "Metropolitan Police Service and City of London Police (data.police.uk)",
     "Street-level crime, latest 36 months", OGL3, None),
]


def log(msg: str) -> None:
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 1. Download (idempotent)
# ---------------------------------------------------------------------------
def download_all(refresh: bool) -> None:
    for rel, url, *_ in DOWNLOADS:
        dest = RAW / rel
        if dest.exists() and dest.stat().st_size > 0 and not refresh:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        log(f"download {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "london-summary-builder/1.0"})
        with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.replace(dest)
    (RAW / "epc").mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 2. Loaders
# ---------------------------------------------------------------------------
def compact_pc(s: pd.Series) -> pd.Series:
    return s.astype("string").str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)


def load_onspd() -> pd.DataFrame:
    zpath = RAW / "onspd" / "ONSPD_NOV_2026.zip"
    with zipfile.ZipFile(zpath) as z:
        name = next(n for n in z.namelist() if re.fullmatch(r"Data/ONSPD_[A-Z]{3}_\d{4}_UK\.csv", n))
        with z.open(name) as fh:
            header = pd.read_csv(fh, nrows=0).columns.tolist()
        pick = {c: next(h for h in header if re.fullmatch(p, h)) for c, p in {
            "pcds": r"pcds", "rgn": r"rgn\d\dcd", "lad": r"lad\d\dcd", "east": r"(os)?east1m",
            "north": r"(os)?nrth1m|north1m", "lat": r"lat", "long": r"long",
            "lsoa21": r"lsoa21cd", "lsoa11": r"lsoa11cd"}.items()}
        with z.open(name) as fh:
            df = pd.read_csv(fh, usecols=list(pick.values()), dtype="string")
    df = df.rename(columns={v: k for k, v in pick.items()})
    df = df[df["rgn"] == LONDON_RGN].copy()
    df["postcode"] = compact_pc(df["pcds"])
    for c in ("east", "north", "lat", "long"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.loc[(df["lat"] > 90) | (df["east"] <= 0), ["lat", "long", "east", "north"]] = np.nan
    log(f"ONSPD: {len(df):,} Greater London postcodes")
    return df.drop(columns=["pcds", "rgn"]).drop_duplicates("postcode").set_index("postcode")


LR_COLS = ["tid", "price", "date", "postcode", "ptype", "old_new", "duration", "paon", "saon",
           "street", "locality", "town", "district", "county", "ppd_cat", "status"]


def load_land_registry() -> pd.DataFrame:
    parts = []
    for y in range(FIRST_YEAR, LAST_YEAR + 1):
        p = RAW / "land_registry" / f"pp-{y}.csv"
        d = pd.read_csv(p, header=None, names=LR_COLS, dtype="string", keep_default_na=False)
        d = d[d["county"] == "GREATER LONDON"]
        parts.append(d)
        log(f"Land Registry {y}: {len(d):,} Greater London records")
    lr = pd.concat(parts, ignore_index=True)
    lr = lr[(lr["status"] != "D") & (lr["ppd_cat"] == "A")]
    lr = lr.drop_duplicates("tid", keep="last")
    lr["price"] = pd.to_numeric(lr["price"], errors="coerce")
    lr["date"] = pd.to_datetime(lr["date"].str[:10], errors="coerce")
    lr["year"] = lr["date"].dt.year
    lr["postcode"] = compact_pc(lr["postcode"])
    lr = lr[lr["postcode"].str.len().between(5, 7) & lr["year"].notna() & (lr["price"] > 0)]
    log(f"Land Registry total: {len(lr):,} standard (category A) Greater London transactions, "
        f"{lr['date'].min():%Y-%m-%d} .. {lr['date'].max():%Y-%m-%d}")
    return lr.reset_index(drop=True)


def _norm_cols(cols):
    return [re.sub(r"[^a-z0-9]+", "_", c.strip().lower()).strip("_") for c in cols]


EPC_WANTED = {
    "postcode": ["postcode"],
    "address1": ["address1", "address_line_1", "address_line1"],
    "address2": ["address2", "address_line_2", "address_line2"],
    "address3": ["address3", "address_line_3", "address_line3"],
    "address": ["address"],
    "uprn": ["uprn"],
    "floor_area": ["total_floor_area"],
    "eff": ["current_energy_efficiency"],
    "pot_rating": ["potential_energy_rating"],
    "date": ["lodgement_date", "lodgement_datetime", "inspection_date"],
    "ptype": ["property_type"],
    "built_form": ["built_form"],
}


def _iter_epc_csvs():
    """Yield (label, opener) for every EPC certificate CSV under data/raw_official/epc/.

    CSVs inside zip archives are streamed directly from the archive (never extracted to disk).
    Recommendation files are skipped by name; any other file without the required columns is
    skipped by its header.
    """
    for path in sorted(glob.glob(str(RAW / "epc" / "**" / "*"), recursive=True)):
        low = path.lower()
        if low.endswith(".csv") and "recommendation" not in Path(low).name:
            yield path, lambda p=path: open(p, "rb")
        elif low.endswith(".zip"):
            z = zipfile.ZipFile(path)
            for n in sorted(z.namelist()):
                if n.lower().endswith(".csv") and "recommendation" not in n.lower():
                    yield f"{Path(path).name}!{n}", lambda z=z, n=n: z.open(n)


def load_epc(london_postcodes: set) -> pd.DataFrame:
    """Stream EPC certificates and keep Greater London ones.

    A certificate is kept when its local authority code is a London borough (E09...) or its postcode
    is a Greater London postcode. Only the needed columns are parsed (pyarrow streaming CSV reader),
    so memory stays bounded even for the all-England archive.
    """
    import pyarrow.compute as pc
    import pyarrow.csv as pacsv

    pc_set = pa.array(sorted(london_postcodes), type=pa.string())
    frames = []
    for label, opener in _iter_epc_csvs():
        with opener() as fh:
            header = fh.readline().decode("utf-8", "replace").strip().split(",")
        norm = _norm_cols(header)
        pick = {}
        for canon, cands in EPC_WANTED.items():
            for c in cands:
                if c in norm:
                    pick[canon] = header[norm.index(c)]
                    break
        if not {"postcode", "floor_area", "eff"} <= pick.keys():
            continue
        la_col = header[norm.index("local_authority")] if "local_authority" in norm else None
        include = sorted(set(pick.values()) | ({la_col} if la_col else set()))
        n_rows = n_kept = 0
        with opener() as fh:
            reader = pacsv.open_csv(
                fh,
                read_options=pacsv.ReadOptions(block_size=64 << 20),
                parse_options=pacsv.ParseOptions(newlines_in_values=True),
                convert_options=pacsv.ConvertOptions(
                    include_columns=include, column_types={c: pa.string() for c in include}),
            )
            for batch in reader:
                n_rows += batch.num_rows
                pcode = pc.utf8_upper(pc.replace_substring_regex(batch.column(pick["postcode"]),
                                                                 r"[^A-Za-z0-9]", ""))
                mask = pc.is_in(pcode, value_set=pc_set)
                if la_col:
                    mask = pc.or_(mask, pc.starts_with(batch.column(la_col), "E09"))
                mask = pc.fill_null(mask, False)
                if not pc.any(mask).as_py():
                    continue
                sub = batch.filter(mask).to_pandas()
                sub = sub.rename(columns={v: k for k, v in pick.items()})
                if la_col and la_col not in pick.values():
                    sub = sub.drop(columns=[la_col])
                sub["postcode"] = compact_pc(sub["postcode"])
                n_kept += len(sub)
                frames.append(sub)
        log(f"EPC: {label}: kept {n_kept:,} of {n_rows:,} certificates")
    if not frames:
        return pd.DataFrame()
    epc = pd.concat(frames, ignore_index=True)
    epc = epc.astype({c: "string" for c in epc.columns})
    for c in EPC_WANTED:
        if c not in epc:
            epc[c] = pd.NA
    if epc["address"].isna().all():
        epc["address"] = epc[["address1", "address2", "address3"]].fillna("").agg(" ".join, axis=1)
    epc["floor_area"] = pd.to_numeric(epc["floor_area"], errors="coerce")
    epc["eff"] = pd.to_numeric(epc["eff"], errors="coerce")
    epc["date"] = pd.to_datetime(epc["date"].str[:10], errors="coerce")
    epc.loc[~epc["floor_area"].between(10, 2000), "floor_area"] = np.nan
    epc.loc[~epc["eff"].between(1, 150), "eff"] = np.nan
    epc["pot_rating"] = epc["pot_rating"].str.strip().str.upper()
    epc["cls"] = epc_class(epc["ptype"], epc["built_form"])
    epc["tokens"] = epc["address"].map(addr_tokens)
    uprn = epc["uprn"].fillna("").astype(str).str.strip()
    addr_key = epc["postcode"].astype(str) + "|" + epc["tokens"].map(lambda t: " ".join(sorted(t)))
    epc["prop_key"] = np.where(uprn != "", "U" + uprn, addr_key)
    epc = epc.sort_values(["prop_key", "date"]).reset_index(drop=True)
    log(f"EPC: {len(epc):,} Greater London domestic certificates, "
        f"{epc['prop_key'].nunique():,} properties")
    return epc


def epc_class(ptype: pd.Series, built_form: pd.Series) -> pd.Series:
    """Map EPC property type/built form onto Land Registry property type codes D/S/T/F."""
    p = ptype.fillna("").str.lower()
    b = built_form.fillna("").str.lower()
    out = pd.Series(pd.NA, index=p.index, dtype="string")
    out[p.str.contains("flat|maisonette")] = "F"
    house = p.str.contains("house|bungalow|park home")
    out[house & b.str.contains("semi")] = "S"
    out[house & b.str.contains("terrace")] = "T"
    out[house & (b == "detached")] = "D"
    return out


TOKEN_RE = re.compile(r"[A-Z0-9]+")
NUM_RE = re.compile(r"\d")


def addr_tokens(s) -> frozenset:
    if s is None or s is pd.NA or (isinstance(s, float) and np.isnan(s)):
        return frozenset()
    s = str(s).upper().replace("FLAT ", " ").replace("APARTMENT ", " ")
    return frozenset(TOKEN_RE.findall(s))


# ---------------------------------------------------------------------------
# 3. Floor area linkage (Land Registry transaction -> EPC certificate)
# ---------------------------------------------------------------------------
def link_floor_area(lr: pd.DataFrame, epc: pd.DataFrame) -> pd.DataFrame:
    """Address-level match within each postcode, then postcode x property-type median fallback.

    A transaction matches a certificate when the numeric tokens of SAON+PAON equal the numeric
    tokens of the EPC address (street numbers excluded only if they are part of the PAON) and the
    alphabetic SAON/PAON tokens are contained in the EPC address. Among matching certificates the
    one lodged closest to (preferably before) the transfer date is used.
    """
    lr = lr.copy()
    lr["tfarea"] = np.nan
    lr["fa_method"] = "none"
    if epc.empty:
        return lr
    by_pc = {pc: g for pc, g in epc[epc["floor_area"].notna()].groupby("postcode", sort=False)}
    lr_tok = (lr["saon"].fillna("") + " " + lr["paon"].fillna("")).map(addr_tokens)
    tf = np.full(len(lr), np.nan)
    for i, (pc, toks, date) in enumerate(zip(lr["postcode"], lr_tok, lr["date"])):
        g = by_pc.get(pc)
        if g is None or not toks:
            continue
        nums = {t for t in toks if NUM_RE.search(t)}
        words = toks - nums
        best = None
        best_gap = None
        for etoks, fa, edate in zip(g["tokens"], g["floor_area"], g["date"]):
            enums = {t for t in etoks if NUM_RE.search(t)}
            if enums != nums or not words <= etoks:
                continue
            gap = (date - edate).days if pd.notna(edate) else 10**6
            gap = gap if gap >= 0 else 10**5 - gap  # prefer certificates lodged before the sale
            if best_gap is None or gap < best_gap:
                best, best_gap = fa, gap
        if best is not None:
            tf[i] = best
    lr["tfarea"] = tf
    lr.loc[lr["tfarea"].notna(), "fa_method"] = "address_match"

    med = (epc[epc["floor_area"].notna() & epc["cls"].notna()]
           .drop_duplicates("prop_key", keep="last")
           .groupby(["postcode", "cls"])["floor_area"].median())
    need = lr["tfarea"].isna() & lr["ptype"].isin(["D", "S", "T", "F"])
    keys = pd.MultiIndex.from_arrays([lr.loc[need, "postcode"], lr.loc[need, "ptype"]])
    fill = med.reindex(keys).to_numpy()
    lr.loc[need, "tfarea"] = fill
    lr.loc[need & lr["tfarea"].notna(), "fa_method"] = "postcode_type_median"
    return lr


# ---------------------------------------------------------------------------
# 4. Location / ESG attributes per postcode
# ---------------------------------------------------------------------------
def nearest(points_xy: np.ndarray, grid_xy: np.ndarray, values: np.ndarray, max_dist: float) -> np.ndarray:
    out = np.full(len(points_xy), np.nan)
    ok = ~np.isnan(points_xy).any(axis=1)
    if ok.any():
        d, idx = cKDTree(grid_xy).query(points_xy[ok], k=1)
        v = values[idx].astype(float)
        v[d > max_dist] = np.nan
        out[ok] = v
    return out


def load_pm25() -> tuple[np.ndarray, np.ndarray]:
    d = pd.read_csv(RAW / "pm25" / "mappm252024g.csv", skiprows=5, na_values=["MISSING"])
    d = d.dropna()
    return d[["x", "y"]].to_numpy(float), d["pm252024g"].to_numpy(float)


PTAL_LUT = {"0": 0, "1A": 1, "1B": 1.5, "2": 2, "3": 3, "4": 4, "5": 5, "6A": 6, "6B": 6.5}


def load_ptal() -> tuple[np.ndarray, np.ndarray]:
    with zipfile.ZipFile(RAW / "ptal" / "2015_PTALs_Grid_Values.zip") as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".xlsx"))
        d = pd.read_excel(io.BytesIO(z.read(name)))
    v = d["PTAL2015"].astype(str).str.upper().str.strip().map(PTAL_LUT)
    d = d.assign(v=v).dropna(subset=["v"])
    return d[["X", "Y"]].to_numpy(float), d["v"].to_numpy(float)


def load_imd() -> pd.Series:
    d = pd.read_csv(RAW / "imd" / "File_7_IoD2025_All_Ranks_Scores_Deciles_Population_Denominators.csv")
    rank_col = next(c for c in d.columns if c.startswith("Index of Multiple Deprivation (IMD) Rank"))
    return d.set_index("LSOA code (2021)")[rank_col].astype(float)


def load_crime() -> tuple[pd.DataFrame, list]:
    frames, months = [], set()
    with zipfile.ZipFile(RAW / "police" / "latest.zip") as z:
        for n in sorted(z.namelist()):
            if re.search(r"/\d{4}-\d{2}-(metropolitan|city-of-london)-street\.csv$", n):
                with z.open(n) as fh:
                    d = pd.read_csv(fh, usecols=["Month", "LSOA code", "Crime type"], dtype="string")
                frames.append(d)
                months.add(n.split("/")[0])
    c = pd.concat(frames, ignore_index=True)
    c = c[c["Crime type"] != "Anti-social behaviour"].dropna(subset=["LSOA code"])
    n_months = len(months)
    per_year = 12.0 / n_months
    agg = c.groupby("LSOA code").agg(crime_total=("Crime type", "size"),
                                      burglary=("Crime type", lambda s: (s == "Burglary").sum()))
    agg = agg * per_year  # annualised counts per LSOA
    log(f"Crime: {len(c):,} recorded crimes, {n_months} months ({min(months)} .. {max(months)}), "
        f"{len(agg):,} LSOAs")
    return agg, sorted(months)


def postcode_attributes(onspd: pd.DataFrame, crime: pd.DataFrame, imd: pd.Series) -> pd.DataFrame:
    a = onspd.copy()
    xy = a[["east", "north"]].to_numpy(float)
    gxy, gv = load_pm25()
    a["pm25"] = nearest(xy, gxy, gv, MAX_PM25_DIST_M)
    gxy, gv = load_ptal()
    a["ptal"] = nearest(xy, gxy, gv, MAX_PTAL_DIST_M)
    a["imd"] = a["lsoa21"].map(imd)
    ct = a["lsoa21"].map(crime["crime_total"])
    bg = a["lsoa21"].map(crime["burglary"])
    # police.uk may still report some areas on LSOA 2011 codes
    a["crime_total"] = ct.fillna(a["lsoa11"].map(crime["crime_total"]))
    a["burglary"] = bg.fillna(a["lsoa11"].map(crime["burglary"]))
    return a


# ---------------------------------------------------------------------------
# 5. Aggregation (same statistical definitions as the original build)
# ---------------------------------------------------------------------------
def _iqr_ratio(x: pd.Series) -> float:
    x = x.dropna()
    if len(x) < 3:
        return np.nan
    m = x.median()
    return np.nan if m <= 0 else float((x.quantile(0.75) - x.quantile(0.25)) / m)


def summarise(tx: pd.DataFrame, key: str, Y: int) -> pd.DataFrame:
    g = tx.groupby(key, sort=True)
    recent = tx[tx["year"] >= Y - 2]
    gr = recent.groupby(key)
    out = pd.DataFrame({
        "n_tx_total": g.size(),
        "n_tx_3y": gr["priceper"].count(),
        "priceper_mean_3y": gr["priceper"].mean(),
        "priceper_median_3y": gr["priceper"].median(),
        "price_iqr_ratio_3y": gr["priceper"].agg(_iqr_ratio),
        "tfarea_median": g["tfarea"].median(),
        "pm25_mean": g["pm25"].mean(),
        "crime_total_mean": g["crime_total"].mean(),
        "burglary_mean": g["burglary"].mean(),
        "ptal_mean": g["ptal"].mean(),
        "imd": g["imd"].mean(),
        "share_freehold": g["is_freehold"].mean(),
        "share_flat": g["is_flat"].mean(),
    })
    p_start = tx[tx["year"].between(Y - 6, Y - 5)].groupby(key)["priceper"].median()
    p_end = tx[tx["year"] >= Y - 1].groupby(key)["priceper"].median()
    ps, pe = p_start.reindex(out.index), p_end.reindex(out.index)
    ok = (ps > 0) & (pe > 0)
    out["cagr_5y_pct"] = np.where(ok, ((pe / ps) ** (1 / 5) - 1) * 100, np.nan)
    out["n_tx_3y"] = out["n_tx_3y"].fillna(0)
    return out


def epc_summary(epc: pd.DataFrame, key: str) -> pd.DataFrame:
    if epc.empty:
        return pd.DataFrame(columns=["epc_current_eff_mean", "epc_potential_ab_share"])
    latest = epc.drop_duplicates("prop_key", keep="last")  # latest certificate per property
    pr = latest["pot_rating"].where(latest["pot_rating"].isin(list("ABCDEFG")))
    latest = latest.assign(pot_ab=np.where(pr.isna(), np.nan, pr.isin(["A", "B"]).astype(float)))
    g = latest.groupby(key)
    return pd.DataFrame({"epc_current_eff_mean": g["eff"].mean(), "epc_potential_ab_share": g["pot_ab"].mean()})


# ---------------------------------------------------------------------------
# 6. Offer Pack aggregates: property-type split, nearby-postcode benchmark, yearly trend.
#    Everything here is aggregated (quartiles over >= NB_MIN_SALES_PER_PC sales per postcode);
#    no address-level or sale-level record leaves the build.
# ---------------------------------------------------------------------------
TYPES = {"flat": ["F"], "house": ["D", "S", "T"]}
TYPE_MIN_SALES = 3          # postcode/outward quartiles only from >= 3 recent priced sales
NB_MAX_POSTCODES = 20       # nearest qualifying postcodes pooled per target
NB_MIN_SALES_PER_PC = 3     # a postcode qualifies with >= 3 recent priced sales of the type
NB_MAX_RADIUS_M = 1500.0
NB_DECAY_M = 250.0          # weight w = 1 / (1 + (d / 250 m)^2)
NB_MIN_POOLED_SALES = 5     # below this, fall back to outward x type quartiles
NB_HIGH = {"min_sales": 30, "max_radius_m": 800.0, "max_dispersion": 0.25}
NB_MEDIUM = {"min_sales": 15, "max_radius_m": 1500.0}


def _tgroup(ptype: pd.Series) -> pd.Series:
    out = pd.Series(pd.NA, index=ptype.index, dtype="object")
    for t, codes in TYPES.items():
        out[ptype.isin(codes)] = t
    return out


def type_summary(recent: pd.DataFrame, alltx: pd.DataFrame, key: str) -> pd.DataFrame:
    frames = []
    for t in TYPES:
        r = recent[recent["tgroup"] == t]
        g = r.groupby(key)["priceper"]
        n = g.count()
        q = g.quantile([0.25, 0.5, 0.75]).unstack()
        q = q.where(n.reindex(q.index) >= TYPE_MIN_SALES)
        fa = alltx[alltx["tgroup"] == t].groupby(key)["tfarea"].median()
        frames.append(pd.DataFrame({
            f"pp_p25_{t}": q.get(0.25), f"pp_p50_{t}": q.get(0.5), f"pp_p75_{t}": q.get(0.75),
            f"n_tx_3y_{t}": n,
        }).join(fa.rename(f"tfarea_median_{t}"), how="outer"))
    out = pd.concat(frames, axis=1)
    out["share_newbuild"] = recent.groupby(key)["is_newbuild"].mean()
    return out


def nearby_benchmark(recent: pd.DataFrame, targets: pd.DataFrame, outward_q: pd.DataFrame, t: str) -> pd.DataFrame:
    """Distance-weighted £/m² quartiles pooled from the nearest qualifying postcodes.

    targets: index = postcode, columns east, north, outward.  outward_q: outward x {p25,p50,p75} for type t.
    Vectorised: (target, neighbour, distance) pairs are expanded to (target, sale) rows, sorted by
    (target, £/m²), and weighted quantiles are read off the per-target cumulative weight.
    """
    s = recent[(recent["tgroup"] == t) & recent["priceper"].notna() & recent["east"].notna()]
    cnt = s.groupby("postcode").size()
    qual = cnt[cnt >= NB_MIN_SALES_PER_PC].index
    s = s[s["postcode"].isin(qual)].sort_values("postcode")
    qpc = s.groupby("postcode", sort=True).agg(east=("east", "first"), north=("north", "first"), n=("priceper", "size"))
    q_start = np.concatenate([[0], np.cumsum(qpc["n"].to_numpy())[:-1]])
    q_cnt = qpc["n"].to_numpy()
    vals = s["priceper"].to_numpy(float)

    txy = targets[["east", "north"]].to_numpy(float)
    ok_t = np.isfinite(txy).all(axis=1)
    tree = cKDTree(qpc[["east", "north"]].to_numpy(float))
    d, j = tree.query(np.where(ok_t[:, None], txy, 0.0), k=NB_MAX_POSTCODES, distance_upper_bound=NB_MAX_RADIUS_M)
    d[~ok_t] = np.inf
    fin = np.isfinite(d)
    ti = np.broadcast_to(np.arange(len(targets))[:, None], d.shape)[fin]
    qi, dd = j[fin], d[fin]

    rep = q_cnt[qi]
    T = np.repeat(ti, rep)
    D = np.repeat(dd, rep)
    within = np.arange(rep.sum()) - np.repeat(np.cumsum(rep) - rep, rep)
    V = vals[np.repeat(q_start[qi], rep) + within]
    W = 1.0 / (1.0 + (D / NB_DECAY_M) ** 2)
    o = np.lexsort((V, T))
    T, V, W = T[o], V[o], W[o]

    nT = len(targets)
    n_sales = np.bincount(T, minlength=nT)
    wsum = np.bincount(T, weights=W, minlength=nT)
    cw = np.cumsum(W)
    gstart = np.concatenate([[0], np.cumsum(n_sales)[:-1]])
    cw_before = np.where(n_sales > 0, cw[np.minimum(gstart, len(cw) - 1)] - W[np.minimum(gstart, len(W) - 1)], 0.0)
    norm = (cw - np.repeat(cw_before, n_sales) - 0.5 * W) / np.repeat(np.where(wsum > 0, wsum, 1), n_sales)
    key = T + np.clip(norm, 0, 0.999999)
    res = {}
    for name, qv in (("p25", 0.25), ("p50", 0.5), ("p75", 0.75)):
        idx = np.searchsorted(key, np.arange(nT) + qv)
        idx = np.clip(idx, 0, len(V) - 1)
        # clamp into the target's own group (the last value when q falls beyond the last midpoint)
        idx = np.minimum(idx, gstart + np.maximum(n_sales, 1) - 1)
        res[name] = np.where(n_sales > 0, V[idx], np.nan)

    n_pc = np.bincount(ti, minlength=nT)
    radius = np.zeros(nT)
    np.maximum.at(radius, ti, dd)
    disp = (res["p75"] - res["p25"]) / res["p50"]
    conf = np.where((n_sales >= NB_HIGH["min_sales"]) & (radius <= NB_HIGH["max_radius_m"])
                    & (disp <= NB_HIGH["max_dispersion"]), 2,
                    np.where(n_sales >= NB_MEDIUM["min_sales"], 1, 0))
    out = pd.DataFrame({
        f"nb_p25_{t}": res["p25"], f"nb_p50_{t}": res["p50"], f"nb_p75_{t}": res["p75"],
        f"nb_n_sales_{t}": n_sales.astype(float), f"nb_n_postcodes_{t}": n_pc.astype(float),
        f"nb_radius_m_{t}": np.where(n_sales > 0, radius, np.nan), f"nb_confidence_{t}": conf.astype(float),
        f"nb_is_fallback_{t}": 0.0,
    }, index=targets.index)

    fb = n_sales < NB_MIN_POOLED_SALES
    oq = outward_q.reindex(targets["outward"])
    for name in ("p25", "p50", "p75"):
        out.loc[fb, f"nb_{name}_{t}"] = oq[name].to_numpy()[fb]
    out.loc[fb, f"nb_confidence_{t}"] = 0.0
    out.loc[fb, f"nb_is_fallback_{t}"] = 1.0
    no_data = out[f"nb_p50_{t}"].isna()
    out.loc[no_data, [f"nb_confidence_{t}", f"nb_is_fallback_{t}"]] = np.nan
    return out


def yearly_trend(tx: pd.DataFrame) -> pd.DataFrame:
    """Median £/m² and sale count per outward code (and London) x year x type (all / flat / house)."""
    s = tx[tx["priceper"].notna()]
    parts = []
    for t in ("all", *TYPES):
        st = s if t == "all" else s[s["tgroup"] == t]
        for level, key in (("outward", st["outward"]), ("london", pd.Series("LONDON", index=st.index))):
            g = st.groupby([key.rename("key"), st["year"]])["priceper"]
            df = pd.DataFrame({"median_priceper": g.median(), "n": g.count()}).reset_index()
            df["level"], df["ptype"] = level, t
            parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    return out[["level", "key", "ptype", "year", "median_priceper", "n"]].sort_values(
        ["level", "key", "ptype", "year"]).reset_index(drop=True)


COLUMNS = ["level", "key", "outward", "n_tx_total", "n_tx_3y", "priceper_mean_3y", "priceper_median_3y",
           "price_iqr_ratio_3y", "tfarea_median", "epc_current_eff_mean", "epc_potential_ab_share",
           "pm25_mean", "crime_total_mean", "burglary_mean", "ptal_mean", "imd", "share_freehold",
           "share_flat", "lat", "long", "cagr_5y_pct", "share_newbuild"]
for _t in TYPES:
    COLUMNS += [f"pp_p25_{_t}", f"pp_p50_{_t}", f"pp_p75_{_t}", f"n_tx_3y_{_t}", f"tfarea_median_{_t}",
                f"nb_p25_{_t}", f"nb_p50_{_t}", f"nb_p75_{_t}", f"nb_n_sales_{_t}", f"nb_n_postcodes_{_t}",
                f"nb_radius_m_{_t}", f"nb_confidence_{_t}", f"nb_is_fallback_{_t}"]
INT_COLUMNS = {"n_tx_total", "n_tx_3y", *(f"n_tx_3y_{t}" for t in TYPES)}
OUT_TREND = ROOT / "data" / "london_trend.parquet"
CACHE = RAW / "_build_cache"


def build(args) -> None:
    if not args.no_download:
        download_all(args.refresh)

    onspd = load_onspd()
    if args.from_cache:
        log(f"reading linked transactions and EPC summaries from {CACHE}")
        lr = pd.read_parquet(CACHE / "lr_linked.parquet")
        epc_pc = pd.read_parquet(CACHE / "epc_postcode.parquet")
        epc_ow = pd.read_parquet(CACHE / "epc_outward.parquet")
        n_epc = int(json.loads((CACHE / "meta.json").read_text())["n_epc_certificates"])
    else:
        lr = load_land_registry()
        epc = load_epc(set(onspd.index) | set(lr["postcode"].unique()))
        if epc.empty and not args.allow_missing_epc:
            sys.exit("No EPC certificates found under data/raw_official/epc/. Download the domestic EPC bulk "
                     "CSV from https://get-energy-performance-data.communities.gov.uk (GOV.UK One Login) and "
                     "place it there, or pass --allow-missing-epc to build without floor area / EPC metrics.")
        lr = link_floor_area(lr, epc)
        epc_pc = epc_summary(epc, "postcode")
        if not epc.empty:
            epc = epc.assign(outward=epc["postcode"].str[:-3])
        epc_ow = epc_summary(epc, "outward")
        n_epc = int(len(epc))
        del epc
        # cache (git-ignored, under raw_official) so the Offer Pack aggregates can be re-run quickly
        CACHE.mkdir(parents=True, exist_ok=True)
        keep = ["postcode", "ptype", "duration", "old_new", "price", "date", "year", "tfarea", "fa_method"]
        lr[keep].to_parquet(CACHE / "lr_linked.parquet", index=False)
        epc_pc.to_parquet(CACHE / "epc_postcode.parquet")
        epc_ow.to_parquet(CACHE / "epc_outward.parquet")
        (CACHE / "meta.json").write_text(json.dumps({"n_epc_certificates": n_epc}))

    lr["priceper"] = np.where(lr["tfarea"] > 0, lr["price"] / lr["tfarea"], np.nan)
    pp = lr["priceper"]
    if pp.notna().any():
        lo, hi = pp[pp > 0].quantile(list(PRICEPER_TRIM))
        lr.loc[(pp <= 0) | (pp < lo) | (pp > hi), "priceper"] = np.nan
    lr["is_freehold"] = (lr["duration"] == "F").astype(float)
    lr["is_flat"] = (lr["ptype"] == "F").astype(float)
    lr["outward"] = lr["postcode"].str[:-3]

    crime, months = load_crime()
    attrs = postcode_attributes(onspd, crime, load_imd())
    lr = lr.join(attrs[["pm25", "ptal", "imd", "crime_total", "burglary"]], on="postcode")

    Y = int(lr["year"].max())
    log(f"Reference year Y={Y}: recent window {Y-2}-{Y}, CAGR {Y-6}-{Y-5} -> {Y-1}-{Y}")

    lr["tgroup"] = _tgroup(lr["ptype"])
    lr["is_newbuild"] = (lr["old_new"] == "Y").astype(float)
    lr = lr.join(attrs[["east", "north"]], on="postcode")
    recent = lr[lr["year"] >= Y - 2]

    pc = summarise(lr, "postcode", Y)
    pc = pc.join(epc_pc).join(attrs[["lat", "long"]])
    pc["level"], pc["outward"] = "postcode", pc.index.str[:-3]
    pc = pc.join(type_summary(recent, lr, "postcode"))

    ow = summarise(lr, "outward", Y).join(epc_ow)
    ll = pc.groupby("outward")[["lat", "long"]].mean()
    ow = ow.join(ll)
    ow["level"], ow["outward"] = "outward", ow.index
    ow = ow.join(type_summary(recent, lr, "outward"))

    targets = attrs.reindex(pc.index)[["east", "north"]].assign(outward=pc["outward"])
    nb_stats = {}
    for t in TYPES:
        oq = ow[[f"pp_p25_{t}", f"pp_p50_{t}", f"pp_p75_{t}"]].set_axis(["p25", "p50", "p75"], axis=1)
        nb = nearby_benchmark(recent, targets, oq, t)
        pc = pc.join(nb)
        conf = nb[f"nb_confidence_{t}"].value_counts().to_dict()
        nb_stats[t] = {"high": int(conf.get(2.0, 0)), "medium": int(conf.get(1.0, 0)),
                       "low_or_fallback": int(conf.get(0.0, 0)),
                       "fallback": int((nb[f"nb_is_fallback_{t}"] == 1).sum()),
                       "no_data": int(nb[f"nb_p50_{t}"].isna().sum())}
        log(f"nearby benchmark [{t}]: {nb_stats[t]}")

    trend = yearly_trend(lr)
    trend_tbl = pa.Table.from_pandas(trend.astype({"year": "int16", "n": "int32", "median_priceper": "float32"}),
                                     preserve_index=False)
    pq.write_table(trend_tbl, OUT_TREND, compression="zstd", compression_level=9)
    log(f"wrote {OUT_TREND} ({OUT_TREND.stat().st_size / 1024**2:.2f} MB, {len(trend):,} rows)")

    tbl = pd.concat([pc, ow]).rename_axis("key").reset_index()
    for c in COLUMNS:
        if c not in tbl:
            tbl[c] = np.nan
    tbl = tbl[COLUMNS]

    fields = []
    for c in COLUMNS:
        if c in ("level", "key", "outward"):
            fields.append(pa.field(c, pa.string()))
        elif c in INT_COLUMNS:
            tbl[c] = tbl[c].fillna(0)
            fields.append(pa.field(c, pa.int32()))
        else:
            fields.append(pa.field(c, pa.float32()))

    fa_counts = lr["fa_method"].value_counts().to_dict()
    build_info = {
        "built_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "builder": "scripts/build_from_official_uk_data.py",
        "year_min": int(lr["year"].min()),
        "year_max": Y,
        "transactions_through": f"{lr['date'].max():%Y-%m-%d}",
        "window_recent_3y": [Y - 2, Y],
        "window_cagr_start": [Y - 6, Y - 5],
        "window_cagr_end": [Y - 1, Y],
        "n_input_rows": int(len(lr)),
        "n_postcodes": int(len(pc)),
        "n_outward": int(len(ow)),
        "floor_area_linkage": {
            "address_match": int(fa_counts.get("address_match", 0)),
            "postcode_type_median": int(fa_counts.get("postcode_type_median", 0)),
            "unmatched": int(fa_counts.get("none", 0)),
        },
        "n_epc_certificates": n_epc,
        "offer_pack": {
            "property_types": TYPES,
            "type_quartiles_min_sales": TYPE_MIN_SALES,
            "nearby_benchmark": {
                "max_postcodes": NB_MAX_POSTCODES, "min_sales_per_postcode": NB_MIN_SALES_PER_PC,
                "max_radius_m": NB_MAX_RADIUS_M, "weight": f"1 / (1 + (d / {NB_DECAY_M:.0f} m)^2)",
                "min_pooled_sales": NB_MIN_POOLED_SALES, "fallback": "outward code x type quartiles",
                "confidence": {"high": NB_HIGH, "medium": NB_MEDIUM, "low": "otherwise or fallback"},
                "counts": nb_stats,
            },
            "trend_file": OUT_TREND.name,
            "trend_last_year_partial_through": f"{lr['date'].max():%Y-%m-%d}",
        },
        "crime_months": [months[0], months[-1]] if months else None,
        "sources": [
            {"publisher": "HM Land Registry", "dataset": f"Price Paid Data {FIRST_YEAR}-{LAST_YEAR} "
             "(standard category A transactions, county = Greater London)", "licence": OGL3,
             "url": LR_BASE},
            {"publisher": "Ministry of Housing, Communities and Local Government",
             "dataset": "Energy Performance of Buildings Data: domestic EPC certificates "
                        "(floor area, current energy efficiency, potential rating)",
             "licence": OGL3 + " (non-address fields)",
             "url": "https://get-energy-performance-data.communities.gov.uk/"},
            {"publisher": "Office for National Statistics", "dataset": "ONS Postcode Directory (November 2026)",
             "licence": OGL3 + "; contains Royal Mail and OS data",
             "url": f"https://www.arcgis.com/home/item.html?id={ONSPD_ITEM}"},
            {"publisher": "Ministry of Housing, Communities and Local Government",
             "dataset": "English Indices of Deprivation 2025, IMD rank by LSOA 2021 (1 = most deprived)",
             "licence": OGL3,
             "url": "https://www.gov.uk/government/statistics/english-indices-of-deprivation-2025"},
            {"publisher": "Department for Environment, Food & Rural Affairs",
             "dataset": "UK-AIR Pollution Climate Mapping background annual mean PM2.5 2024, 1 km grid",
             "licence": OGL3, "url": "https://uk-air.defra.gov.uk/data/pcm-data"},
            {"publisher": "Transport for London (London Datastore)",
             "dataset": "Public Transport Accessibility Levels 2015, 100 m grid "
                        "(latest bulk release; current values are published only in TfL WebCAT)",
             "licence": OGL2,
             "url": "https://data.london.gov.uk/dataset/public-transport-accessibility-levels-24rz6"},
            {"publisher": "Metropolitan Police Service and City of London Police (data.police.uk)",
             "dataset": "Street-level crime, annualised counts per LSOA excluding anti-social behaviour"
                        + (f", {months[0]} to {months[-1]}" if months else ""),
             "licence": OGL3, "url": "https://data.police.uk/data/"},
        ],
        "attribution": [
            "Contains HM Land Registry data (c) Crown copyright and database right 2026. "
            "This data is licensed under the Open Government Licence v3.0.",
            "Contains public sector information licensed under the Open Government Licence v3.0.",
            "Contains OS data (c) Crown copyright and database right 2026.",
            "Contains Royal Mail data (c) Royal Mail copyright and database right 2026.",
            "Contains National Statistics data (c) Crown copyright and database right 2026.",
            "PTAL data: Transport for London, licensed under the Open Government Licence v2.0.",
        ],
    }
    schema = pa.schema(fields, metadata={"build_info": json.dumps(build_info)})
    table = pa.Table.from_pandas(tbl, schema=schema, preserve_index=False)
    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, OUT_PARQUET, compression="zstd", compression_level=9)
    build_info["parquet_mb"] = round(OUT_PARQUET.stat().st_size / 1024**2, 2)
    # rewrite once more so parquet_mb is recorded inside the file as well
    table = table.replace_schema_metadata({"build_info": json.dumps(build_info)})
    pq.write_table(table, OUT_PARQUET, compression="zstd", compression_level=9)
    log(f"wrote {OUT_PARQUET} ({build_info['parquet_mb']} MB): {len(pc):,} postcodes, {len(ow):,} outward codes")
    log("floor area linkage: " + json.dumps(build_info["floor_area_linkage"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-download", action="store_true", help="use files already in data/raw_official/")
    ap.add_argument("--refresh", action="store_true", help="re-download every source file")
    ap.add_argument("--allow-missing-epc", action="store_true",
                    help="build even if no EPC files are present (priceper and EPC metrics will be null)")
    ap.add_argument("--from-cache", action="store_true",
                    help="reuse the linked transactions cached by the last full build (skips LR + EPC parsing)")
    build(ap.parse_args())
