"""London Rent Check: data files, calculation, free web routes, paid API route and the PDF."""
import csv
from pathlib import Path

import pytest

from conftest import RAPIDAPI_SECRET

ROOT = Path(__file__).resolve().parents[1]
BYPASS = {"X-RapidAPI-Proxy-Secret": RAPIDAPI_SECRET}
API = "/api/v1/rent-check"
E15 = {"postcode": "E15 1AZ", "rent": 1900, "rent_period": "pcm", "bedroom_type": "2"}


def post(client, body, path="/web/rent-check", **kw):
    return client.post(path, json=body, **kw)


# ---- data files ------------------------------------------------------------
def test_rent_csv_covers_every_borough_and_never_stores_zero():
    rows = list(csv.DictReader((ROOT / "data" / "london_rents.csv").open(encoding="utf-8")))
    codes = {r["borough_code"] for r in rows}
    assert len(codes) == 33 and len(rows) == 33 * 5
    assert {r["bedrooms"] for r in rows} == {"any", "1", "2", "3", "4plus"}
    assert len({r["period"] for r in rows}) == 1
    with_rent = {r["borough_code"] for r in rows if r["bedrooms"] == "any" and r["mean_rent_gbp"]}
    assert len(with_rent) >= 30
    for r in rows:  # suppressed cells are empty, never 0
        assert r["mean_rent_gbp"] == "" or 300 <= float(r["mean_rent_gbp"]) <= 20000, r


def test_ingest_cleaning_of_suppressed_cells():
    import importlib.util
    spec = importlib.util.spec_from_file_location("ingest_rents", ROOT / "scripts" / "ingest_rents.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    for v in (None, "", "[x]", "[c]", "[z]", "..", "-", "n/a", 0, -5, float("nan"), "abc"):
        assert m.clean_rent(v) is None, v
    assert m.clean_rent(1727) == 1727 and m.clean_rent("1,727") == 1727 and m.clean_rent(1727.4) == 1727
    assert m.clean_change("[x]") is None and m.clean_change(2.44) == 2.4 and m.clean_change(-1.26) == -1.3


def test_health_reports_rent_data(client):
    h = client.get("/health").json()["rent_check"]
    assert h["loaded"] is True and h["error"] is None
    assert h["boroughs_with_rent"] >= 30 and h["postcodes_mapped"] > 150_000
    assert "Price Index of Private Rents" in h["source"]


# ---- calculation -------------------------------------------------------------
def test_rent_check_like_for_like(client):
    r = post(client, E15)
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["postcode"] == "E15 1AZ" and d["borough"]["name"] == "Newham" and d["borough"]["match"] == "postcode"
    b = d["benchmark"]
    assert b["available"] is True and b["like_for_like"] is True and b["basis_bedrooms"] == "2"
    assert b["difference_gbp"] == 1900 - b["mean_rent_gbp"]
    assert b["difference_pct"] == pytest.approx(100 * b["difference_gbp"] / b["mean_rent_gbp"], abs=0.06)
    assert b["verdict"] in ("below", "around", "above", "well_above") and b["verdict_label"]
    assert set(b["borough_rents"]) == {"any", "1", "2", "3", "4plus"}
    assert d["context"]["ptal"] is not None and d["context"]["london_scores"]["safety"] is not None
    assert len(d["checklist"]) >= 8 and {c["status"] for c in d["checklist"]} <= {"in_force", "planned"}
    assert d["source"]["licence"] == "Open Government Licence v3.0"


@pytest.mark.parametrize("rent,verdict", [(0.80, "below"), (1.00, "around"), (1.09, "around"),
                                          (1.20, "above"), (1.40, "well_above")])
def test_verdict_bands(client, rent, verdict):
    mean = post(client, E15).json()["benchmark"]["mean_rent_gbp"]
    d = post(client, {**E15, "rent": round(mean * rent)}).json()
    assert d["benchmark"]["verdict"] == verdict


def test_weekly_rent_is_converted(client):
    d = post(client, {**E15, "rent": 450, "rent_period": "pw"}).json()
    assert d["input"]["monthly_rent_gbp"] == 1950 and d["input"]["rent_period"] == "pw"
    assert d["benchmark"]["difference_gbp"] == 1950 - d["benchmark"]["mean_rent_gbp"]
    # the same number typed as monthly is flagged as a probable weekly figure
    w = post(client, {**E15, "rent": 450}).json()["warnings"]
    assert any("'pw'" in x for x in w)


def test_deposit_caps(client):
    d = post(client, {**E15, "rent": 2600}).json()["deposit"]
    assert d == {"cap_weeks": 5, "max_deposit_gbp": 3000, "max_holding_deposit_gbp": 600,
                 "max_rent_in_advance_gbp": 2600}
    assert post(client, {**E15, "rent": 5000}).json()["deposit"]["cap_weeks"] == 6   # £60k a year


def test_cheaper_boroughs_are_nearby_and_cheaper(client):
    d = post(client, {"postcode": "N1 9GU", "rent": 2800, "bedroom_type": "2"}).json()
    near = d["cheaper_boroughs"]
    assert near["saving_basis"] == "borough_average" and 1 <= len(near["boroughs"]) <= 3
    for r in near["boroughs"]:
        assert r["distance_km"] <= 10 and r["mean_rent_gbp"] < d["benchmark"]["mean_rent_gbp"]
        assert r["saving_per_month_gbp"] == d["benchmark"]["mean_rent_gbp"] - r["mean_rent_gbp"]
    savings = [r["saving_per_month_gbp"] for r in near["boroughs"]]
    assert savings == sorted(savings, reverse=True)


# ---- graceful degradation ------------------------------------------------------
def test_city_of_london_has_no_benchmark_but_still_answers(client):
    r = post(client, {"postcode": "EC3N 1BL", "rent": 2500, "bedroom_type": "1"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["borough"]["name"] == "City of London"
    b = d["benchmark"]
    assert b["available"] is False and b["verdict"] is None and b["mean_rent_gbp"] is None
    assert b["reason"].startswith("Insufficient official sample")
    assert d["context"] is not None and d["context"]["ptal"] is not None
    assert len(d["checklist"]) >= 8
    assert d["cheaper_boroughs"]["saving_basis"] == "your_rent"
    pdf = post(client, {"postcode": "EC2V 7HH", "rent": 2500, "bedroom_type": "1"}, "/web/tenant-pack.pdf")  # no area data either
    assert pdf.status_code == 200 and pdf.content[:5] == b"%PDF-"


@pytest.mark.parametrize("kind", ["room", "studio"])
def test_room_and_studio_have_reference_only(client, kind):
    d = post(client, {**E15, "rent": 900, "bedroom_type": kind}).json()
    b = d["benchmark"]
    assert b["available"] is False and b["like_for_like"] is False and b["verdict"] is None
    assert b["basis_bedrooms"] == "1" and b["mean_rent_gbp"] > 0 and "1-bed average" in b["reason"]
    assert d["checklist"] and d["context"]
    assert not any("'pw'" in w for w in d["warnings"])      # a £900 room is not mistaken for a weekly rent
    low = post(client, {**E15, "rent": 220, "bedroom_type": kind}).json()
    assert any("'pw'" in w for w in low["warnings"])


def test_outward_code_uses_majority_borough(client):
    d = post(client, {"postcode": "N1", "rent": 2000, "bedroom_type": "1"}).json()
    assert d["borough"]["match"] == "outward_majority" and d["borough"]["name"] == "Islington"
    assert any("more than one borough" in w for w in d["warnings"])


def test_rent_check_errors(client):
    assert post(client, {**E15, "postcode": "NOT A PC"}).status_code == 422
    assert post(client, {**E15, "postcode": "M1 1AE"}).status_code == 404       # Manchester
    assert post(client, {**E15, "rent": 0}).status_code == 422
    assert post(client, {**E15, "rent": 20}).status_code == 422                 # £20 a month
    assert post(client, {**E15, "bedroom_type": "5"}).status_code == 422
    assert post(client, {**E15, "rent_period": "yearly"}).status_code == 422


# ---- routes: free on the web, x402 on the API ------------------------------------
def test_api_route_follows_the_x402_toggle(client):
    import main
    assert API in main.PAID_PATHS
    assert post(client, E15, API).status_code == 402
    assert post(client, E15, API, headers={"X-RapidAPI-Proxy-Secret": "wrong"}).status_code == 402
    r = post(client, E15, API, headers=BYPASS)
    assert r.status_code == 200 and r.json() == post(client, E15).json()
    # web routes stay free with x402 enabled
    assert "/web/rent-check" not in main.PAID_PATHS and "/web/tenant-pack.pdf" not in main.PAID_PATHS


def test_tenant_pack_pdf(client):
    r = post(client, {**E15, "rent": 450, "rent_period": "pw"}, "/web/tenant-pack.pdf")
    assert r.status_code == 200 and r.headers["content-type"] == "application/pdf"
    assert "london_tenant_check_E151AZ.pdf" in r.headers["content-disposition"]
    assert r.content[:5] == b"%PDF-" and r.content.count(b"/Type /Page\n") == 2
    assert len(r.content) < 400_000


def test_discovery_docs_list_rent_check(client):
    assert API in client.get("/llms.txt").text
    card = client.get("/.well-known/agent.json").json()
    assert any(e["url"].endswith(API) for e in card["endpoints"])
    assert API in client.get("/openapi.json").json()["paths"]


def test_buy_lookup_has_rough_gross_yield(client):
    d = client.get("/web/lookup", params={"postcode": "E15 1AZ"}).json()
    y = d["gross_yield"]
    assert y["borough_name"] == "Newham" and y["bedrooms"] == "2" and y["home_m2"] == 70
    assert y["pct"] == pytest.approx(100 * y["monthly_rent_gbp"] * 12 / (d["median_price_per_sqm_3y_gbp"] * 70), abs=0.06)
    assert 1 < y["pct"] < 15


# ---- "Find an area" in Rent mode: borough explorer -------------------------------
BOROUGH_KEYS = {"borough_code", "borough_name", "rent_1", "rent_2", "rent_3", "rent_4plus",
                "rent_change_pct_1", "rent_change_pct_2", "rent_change_pct_3", "rent_change_pct_4plus",
                "ptal", "crime_per_year", "epc_efficiency", "n_postcodes"}


def test_borough_explorer_rows(client):
    r = client.get("/web/explore-boroughs")
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["total"] == len(d["rows"]) == 32 and d["bedrooms"] == ["1", "2", "3", "4plus"]
    assert [x["borough_name"] for x in d["excluded"]] == ["City of London"]    # no ONS rent: left out, with a reason
    assert "no average rent" in d["excluded"][0]["reason"]
    names = [x["borough_name"] for x in d["rows"]]
    assert "City of London" not in names and names == sorted(names) and len(set(names)) == 32
    for row in d["rows"]:
        assert set(row) == BOROUGH_KEYS
        assert 0 <= row["ptal"] <= 6.5 and 50 <= row["epc_efficiency"] <= 90 and row["crime_per_year"] > 0
        assert row["n_postcodes"] > 1000
        assert row["rent_1"] < row["rent_2"] < row["rent_3"] < row["rent_4plus"]
    # rents are the ONS figures, not re-derived
    csv_rents = {(x["borough_name"], x["bedrooms"]): x["mean_rent_gbp"]
                 for x in csv.DictReader((ROOT / "data" / "london_rents.csv").open(encoding="utf-8"))}
    for row in d["rows"]:
        for k in ("1", "2", "3", "4plus"):
            assert row[f"rent_{k}"] == int(float(csv_rents[(row["borough_name"], k)]))
    assert sum(x["n_postcodes"] for x in d["rows"]) > 110_000      # nearly every summary postcode is mapped


def test_borough_means_match_an_independent_calculation(client):
    """Newham's transport / crime / EPC = plain mean over its unit postcodes in the summary data."""
    import math

    import main
    import rent_check

    rows = {x["borough_name"]: x for x in client.get("/web/explore-boroughs").json()["rows"]}
    rs, st = rent_check.rents, main.store
    vals = {"ptal_mean": [], "crime_total_mean": [], "epc_current_eff_mean": []}
    n = 0
    for pc in st.index["postcode"]:
        b = rs.borough_for(pc, pc[:-3], "full")
        if b and b["match"] == "postcode" and b["name"] == "Newham":
            n += 1
            rec = st.get("postcode", pc)
            for col in vals:
                if rec[col] is not None and not math.isnan(rec[col]):
                    vals[col].append(rec[col])
    newham = rows["Newham"]
    assert newham["n_postcodes"] == n
    assert newham["ptal"] == pytest.approx(sum(vals["ptal_mean"]) / len(vals["ptal_mean"]), abs=0.006)
    assert newham["epc_efficiency"] == pytest.approx(
        sum(vals["epc_current_eff_mean"]) / len(vals["epc_current_eff_mean"]), abs=0.06)
    assert newham["crime_per_year"] == pytest.approx(
        sum(vals["crime_total_mean"]) / len(vals["crime_total_mean"]), abs=0.51)


def test_borough_explorer_csv(client):
    r = client.get("/web/explore-boroughs.csv", params={"min_ptal": 4, "sort": "rent_2", "order": "asc"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    assert "london_borough_rents.csv" in r.headers["content-disposition"]
    text = r.content.decode("utf-8-sig")
    data = [line for line in text.splitlines() if line and not line.startswith("#")]
    rows = list(csv.DictReader(data))
    assert 3 <= len(rows) < 32 and all(float(x["ptal"]) >= 4 for x in rows)
    rents = [int(x["rent_2"]) for x in rows]
    assert rents == sorted(rents)
    assert "Office for National Statistics" in text and "Open Government Licence v3.0" in text
    assert client.get("/web/explore-boroughs.csv", params={"sort": "nonsense"}).status_code == 200


def test_borough_explorer_is_free_and_buy_explorer_is_unchanged(client):
    import main
    assert not any("explore" in p for p in main.PAID_PATHS)          # free with x402 enabled
    d = client.get("/web/explore").json()                            # Buy mode: still 249 outward codes
    assert len(d["rows"]) == 249 and "outward_code" in d["rows"][0] and "borough_name" not in d["rows"][0]


def test_app_has_rent_mode_on_find_an_area(client):
    html = client.get("/app").text
    assert "compare 32 London boroughs side by side" in html
    assert "compare 249 London areas side by side" in html           # Buy copy untouched
    for marker in ('id="xmode-rent"', 'id="rent-filter-form"', 'data-xperiod="pw"', 'name="bedrooms"',
                   'id="rent-explore-body"', 'data-rpreset="commute"'):
        assert marker in html, marker
    assert "{{" not in html
