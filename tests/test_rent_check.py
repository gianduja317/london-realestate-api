"""London Rent Check: data files, calculation, free web routes, paid API route and the PDF."""
import csv
from pathlib import Path

import pytest

from conftest import RAPIDAPI_SECRET

ROOT = Path(__file__).resolve().parents[1]
BYPASS = {"X-RapidAPI-Proxy-Secret": RAPIDAPI_SECRET}
API = "/api/v1/rent-check"
E15 = {"postcode": "E15 1AZ", "rent": 1900, "rent_period": "pcm", "bedroom_type": "2"}
# E20 has no local 3-bed, room or studio figure, so these fall back to the Newham borough average
E20 = {"postcode": "E20", "rent": 2300, "rent_period": "pcm", "bedroom_type": "3"}
LOCAL_PERIOD = "Apr 2025 – Mar 2026, ONS recorded rents"


def snapshot():
    """The outward-code rent rows as published, keyed by (outward code, rent type)."""
    rows = csv.DictReader((ROOT / "data" / "london_rent_snapshot_outward.csv").open(encoding="utf-8"))
    return {(r["outward_code"], r["bedrooms"]): r for r in rows}


def borough_snapshot():
    """The same release's borough rows, keyed by (borough name, rent type)."""
    rows = csv.DictReader((ROOT / "data" / "london_rent_snapshot_borough.csv").open(encoding="utf-8"))
    return {(r["borough_name"], r["bedrooms"]): r for r in rows}


def borough_mean(name, bedrooms):
    for r in csv.DictReader((ROOT / "data" / "london_rents.csv").open(encoding="utf-8")):
        if r["borough_name"] == name and r["bedrooms"] == bedrooms:
            return int(float(r["mean_rent_gbp"]))
    raise KeyError((name, bedrooms))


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
    local = h["local_rents"]
    assert local["error"] is None and local["outward_codes"] > 200 and local["cells"] > 900
    assert local["period"] == "Apr 2025 – Mar 2026" and "Private rental market in London" in local["source"]
    assert local["borough_cells"] > 180                       # 33 boroughs x 6 rent types, less suppressed cells


def test_borough_recorded_rents_file():
    """Every borough x six rent types from the same ONS release; suppressed cells empty, never 0."""
    rows = borough_snapshot()
    assert len(rows) == 33 * 6 and len({k[0] for k in rows}) == 33
    assert sum(1 for (n, k), r in rows.items() if k == "room" and r["low_sample"] == "0") == 32
    assert rows[("City of London", "room")]["low_sample"] == "1" and rows[("City of London", "room")]["median_rent_pcm"] == ""
    th = rows[("Tower Hamlets", "room")]
    assert (th["median_rent_pcm"], th["p25_rent_pcm"], th["p75_rent_pcm"]) == ("862", "770", "1021")


# ---- calculation -------------------------------------------------------------
def test_rent_check_like_for_like(client):
    r = post(client, E15)
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["postcode"] == "E15 1AZ" and d["borough"]["name"] == "Newham" and d["borough"]["match"] == "postcode"
    b = d["benchmark"]
    assert b["available"] is True and b["like_for_like"] is True and b["basis_bedrooms"] == "2"
    assert b["level"] == "outward" and b["area_label"] == "E15"        # local figures come first
    assert b["difference_gbp"] == 1900 - b["reference_rent_gbp"]
    assert b["difference_pct"] == pytest.approx(100 * b["difference_gbp"] / b["reference_rent_gbp"], abs=0.06)
    assert b["verdict"] in ("below", "around", "above", "well_above") and b["verdict_label"]
    assert set(b["borough_rents"]) == {"any", "1", "2", "3", "4plus"}
    assert d["context"]["ptal"] is not None and d["context"]["london_scores"]["safety"] is not None
    assert len(d["checklist"]) >= 8 and {c["status"] for c in d["checklist"]} <= {"in_force", "planned"}
    assert d["source"]["licence"] == "Open Government Licence v3.0"


@pytest.mark.parametrize("rent,verdict", [(0.80, "below"), (1.00, "around"), (1.09, "around"),
                                          (1.20, "above"), (1.40, "well_above")])
def test_verdict_bands(client, rent, verdict):
    """Borough fallback: +/-10% bands around the borough average."""
    mean = post(client, E20).json()["benchmark"]["mean_rent_gbp"]
    b = post(client, {**E20, "rent": round(mean * rent)}).json()["benchmark"]
    assert b["method"] == "borough_mean" and b["verdict"] == verdict and "borough average" in b["verdict_label"]


def test_weekly_rent_is_converted(client):
    d = post(client, {**E15, "rent": 450, "rent_period": "pw"}).json()
    assert d["input"]["monthly_rent_gbp"] == 1950 and d["input"]["rent_period"] == "pw"
    assert d["benchmark"]["difference_gbp"] == 1950 - d["benchmark"]["reference_rent_gbp"]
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
    home = d["benchmark"]["borough_rents"]["2"]          # borough against borough, never against local figures
    assert home == borough_mean("Islington", "2")
    for r in near["boroughs"]:
        assert r["distance_km"] <= 10 and r["mean_rent_gbp"] < home
        assert r["saving_per_month_gbp"] == home - r["mean_rent_gbp"]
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
def test_room_and_studio_use_the_borough_from_the_same_release(client, kind):
    """No E20 row for a room or studio: the verdict uses the room / studio rents ONS recorded across Newham."""
    assert snapshot()[("E20", kind)]["low_sample"] == "1"
    row = borough_snapshot()[("Newham", kind)]
    d = post(client, {**E20, "rent": 900, "bedroom_type": kind}).json()
    b = d["benchmark"]
    assert b["available"] is True and b["like_for_like"] is True and b["basis_bedrooms"] == kind
    assert b["level"] == "borough_recorded" and b["area_label"] == "Newham" and b["method"] == "quartile_range"
    assert (b["median_rent_gbp"], b["p25_rent_gbp"], b["p75_rent_gbp"]) == (
        int(row["median_rent_pcm"]), int(row["p25_rent_pcm"]), int(row["p75_rent_pcm"]))    # unadjusted
    assert b["period_label"] == LOCAL_PERIOD and b["size_reference"] is None and b["reason"] is None
    assert any(f"too few {kind} rents in E20" in n and "across Newham" in n for n in b["notes"])
    assert b["borough_recorded_rents"][kind]["median"] == int(row["median_rent_pcm"])
    assert "Private rental market in London" in d["source"]["source"]          # never the PIPR averages
    assert d["cheaper_boroughs"]["boroughs"] == [] and "whole 1- to 4+ bedroom homes" in d["cheaper_boroughs"]["skipped"]
    assert d["nearby_local"]["areas"] and d["nearby_local"]["bedrooms"] == kind   # local colour, shown alongside
    assert d["checklist"] and d["context"]
    assert not any("'pw'" in w for w in d["warnings"])      # a £900 room is not mistaken for a weekly rent
    low = post(client, {**E20, "rent": 220, "bedroom_type": kind}).json()
    assert any("'pw'" in w for w in low["warnings"])


def test_room_without_a_figure_lists_the_nearest_areas_that_have_one(client):
    """E3 room: judged on Tower Hamlets, with the closest outward codes (within 5 km) that have a room figure."""
    d = post(client, {"postcode": "E3 4PE", "rent": 1000, "bedroom_type": "room"}).json()
    b = d["benchmark"]
    assert b["level"] == "borough_recorded" and b["area_label"] == "Tower Hamlets"
    assert (b["p25_rent_gbp"], b["median_rent_gbp"], b["p75_rent_gbp"]) == (770, 862, 1021)
    assert b["verdict"] == "around" and b["outside_range_gbp"] == 0          # £1,000 sits inside £770 to £1,021
    nl = d["nearby_local"]
    assert nl["bedrooms"] == "room" and nl["max_km"] == 5.0 and 1 <= len(nl["areas"]) <= 4
    km = [a["distance_km"] for a in nl["areas"]]
    assert km == sorted(km) and km[-1] <= 5.0
    rows = snapshot()
    for a in nl["areas"]:
        row = rows[(a["outward_code"], "room")]
        assert row["low_sample"] == "0" and a["median_rent_gbp"] == int(row["median_rent_pcm"])   # unadjusted
        assert a["outward_code"] != "E3" and a["lat"] and a["long"]
    assert [a["outward_code"] for a in nl["areas"]][:2] == ["E2", "E1"]


def test_room_with_no_figure_in_the_area_or_borough_has_no_verdict(client):
    """City of London room: no outward or borough figure, so no verdict, nearby areas and a whole 1-bed for scale."""
    assert snapshot()[("EC2V", "room")]["low_sample"] == "1"
    assert borough_snapshot()[("City of London", "room")]["low_sample"] == "1"
    d = post(client, {"postcode": "EC2V 7HH", "rent": 1000, "bedroom_type": "room"}).json()
    b = d["benchmark"]
    assert d["borough"]["name"] == "City of London"
    assert b["available"] is False and b["like_for_like"] is False and b["verdict"] is None
    assert b["level"] == "borough" and b["borough_recorded_rents"] is None
    assert "too few room rents in EC2V or across City of London" in b["reason"]
    assert d["nearby_local"]["areas"] and "Private rental market in London" in d["source"]["source"]
    ref = b["size_reference"]
    if ref is not None:
        v = ref.get("median_rent_gbp") or ref.get("mean_rent_gbp")
        pricey = post(client, {"postcode": "EC2V 7HH", "rent": v + 100, "bedroom_type": "room"}).json()
        assert any("costs more than a typical whole 1-bed home" in w for w in pricey["warnings"])
    # a like-for-like room keeps its verdict, with no borough list and no nearby list
    e14 = post(client, {"postcode": "E14", "rent": 850, "bedroom_type": "room"}).json()
    assert e14["benchmark"]["available"] is True and e14["nearby_local"] is None and e14["cheaper_boroughs"]["skipped"]
    # whole homes are unchanged
    two = post(client, E15).json()
    assert two["nearby_local"] is None and "skipped" not in two["cheaper_boroughs"]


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


# ---- outward-code figures first, borough average as the fallback ----------------------
def test_snapshot_csv_is_aggregates_only():
    rows = list(csv.DictReader((ROOT / "data" / "london_rent_snapshot_outward.csv").open(encoding="utf-8")))
    assert list(rows[0]) == ["outward_code", "bedrooms", "sample_count", "median_rent_pcm", "mean_rent_pcm",
                             "p25_rent_pcm", "p75_rent_pcm", "period", "low_sample"]   # no addresses, no listings
    by_code = {}
    for r in rows:
        by_code.setdefault(r["outward_code"], set()).add(r["bedrooms"])
        if r["low_sample"] == "1":
            assert r["median_rent_pcm"] == ""
        else:
            assert 200 <= int(r["median_rent_pcm"]) <= 30000 and int(r["sample_count"]) >= 10
        if r["p25_rent_pcm"]:
            assert int(r["p25_rent_pcm"]) <= int(r["median_rent_pcm"]) <= int(r["p75_rent_pcm"])
    assert all(v == {"room", "studio", "1", "2", "3", "4plus"} for v in by_code.values())


def test_outward_lookup_uses_the_published_quartiles(client):
    """E3 1-bed: exact outward row, verdict from the 25th to 75th percentile range, figures unadjusted."""
    row = snapshot()[("E3", "1")]
    p25, median, p75 = int(row["p25_rent_pcm"]), int(row["median_rent_pcm"]), int(row["p75_rent_pcm"])
    body = {"postcode": "E3 2AA", "rent": median, "bedroom_type": "1"}
    d = post(client, body).json()
    b = d["benchmark"]
    assert d["borough"]["name"] == "Tower Hamlets"
    assert b["available"] is True and b["like_for_like"] is True and b["basis_bedrooms"] == "1"
    assert b["level"] == "outward" and b["method"] == "quartile_range" and b["area_label"] == "E3"
    assert (b["p25_rent_gbp"], b["median_rent_gbp"], b["p75_rent_gbp"]) == (p25, median, p75)
    assert b["reference_rent_gbp"] == median and b["mean_rent_gbp"] == int(row["mean_rent_pcm"])
    assert b["sample_count"] == int(row["sample_count"]) and b["small_sample"] is False
    assert b["verdict"] == "around" and b["verdict_label"] == "Within the typical local range"
    assert b["difference_gbp"] == 0 and b["outside_range_gbp"] == 0
    assert b["period_label"] == LOCAL_PERIOD and b["period"] == "2025-04 to 2026-03"
    assert b["annual_change_pct"] is None                       # borough index growth is not applied to local rents
    assert any("Asking rents on property portals today may be higher" in n for n in b["notes"])
    assert not any("Small local sample" in n for n in b["notes"])
    assert set(b["local_rents"]) == {"room", "studio", "1", "2", "3", "4plus"} and b["local_rents"]["room"] is None
    assert b["local_rents"]["2"]["median"] == int(snapshot()[("E3", "2")]["median_rent_pcm"])
    assert b["borough_rents"]["1"] == borough_mean("Tower Hamlets", "1")         # still shown, separately
    assert "Private rental market in London" in d["source"]["source"]
    assert "Price Index of Private Rents" in d["borough_source"]["source"]
    assert d["source"]["licence"] == d["borough_source"]["licence"] == "Open Government Licence v3.0"


def test_quartile_verdicts(client):
    row = snapshot()[("E3", "1")]
    p25, p75 = int(row["p25_rent_pcm"]), int(row["p75_rent_pcm"])
    cases = [(p25 - 100, "below", "Below the typical local range", -100),
             (p25, "around", "Within the typical local range", 0),          # the ends of the range count as inside
             (p75, "around", "Within the typical local range", 0),
             (p75 + 50, "above", "Above the typical local range", 50),
             (p75 * 2, "above", "Above the typical local range", p75)]      # no "well above" band for a range
    for rent, verdict, label, outside in cases:
        b = post(client, {"postcode": "E3", "rent": rent, "bedroom_type": "1"}).json()["benchmark"]
        assert (b["verdict"], b["verdict_label"], b["outside_range_gbp"]) == (verdict, label, outside), rent
    weekly = post(client, {"postcode": "E3", "rent": p75 * 12 / 52, "rent_period": "pw", "bedroom_type": "1"}).json()
    assert weekly["input"]["monthly_rent_gbp"] == p75 and weekly["benchmark"]["verdict"] == "around"


def test_room_with_a_local_figure_gets_a_verdict(client):
    """E14 room: ONS publishes a local room figure, so a room is compared like for like."""
    row = snapshot()[("E14", "room")]
    assert row["low_sample"] == "0" and row["p25_rent_pcm"]
    d = post(client, {"postcode": "E14", "rent": int(row["median_rent_pcm"]), "bedroom_type": "room"}).json()
    b = d["benchmark"]
    assert b["available"] is True and b["like_for_like"] is True and b["basis_bedrooms"] == "room"
    assert b["level"] == "outward" and b["method"] == "quartile_range" and b["reason"] is None
    assert b["median_rent_gbp"] == int(row["median_rent_pcm"]) and b["verdict"] == "around"
    assert d["cheaper_boroughs"]["boroughs"] == [] and d["cheaper_boroughs"]["skipped"]   # borough tables have no room figure
    assert not any("1-bed home" in w for w in d["warnings"])


def test_room_just_above_recorded_rents_is_worded_as_usual_for_an_advert(client):
    """Room adverts include bills and sit above recorded rents: up to 30% over keeps 'above' but is not a warning."""
    row = snapshot()[("E14", "room")]
    p25, p75 = int(row["p25_rent_pcm"]), int(row["p75_rent_pcm"])

    def room(rent, code="E14"):
        return post(client, {"postcode": code, "rent": rent, "bedroom_type": "room"}).json()["benchmark"]

    b = room(p75 + 60)
    assert b["verdict"] == "above" and b["advert_allowance"] is True and b["verdict_tone"] == "neutral"
    assert b["verdict_label"] == "Above recorded rents, usual for a room advert"
    assert (b["p25_rent_gbp"], b["p75_rent_gbp"], b["outside_range_gbp"]) == (p25, p75, 60)    # figures unchanged
    assert any("bills included" in n for n in b["notes"])
    edge = room(int(p75 * 1.30))                              # the allowance ends at 30% over the range
    assert edge["advert_allowance"] is True and edge["verdict_tone"] == "neutral"
    far = room(int(p75 * 1.30) + 5)
    assert far["verdict"] == "above" and far["advert_allowance"] is False and far["verdict_tone"] == "caution"
    assert far["verdict_label"] == "Above the typical local range"
    inside = room(p75)
    assert inside["verdict"] == "around" and inside["advert_allowance"] is False and inside["verdict_tone"] == "neutral"
    assert any("bills included" in n for n in inside["notes"])            # the note is shown for every local room figure
    low = room(p25 - 50)
    assert low["verdict"] == "below" and low["verdict_tone"] == "good" and low["advert_allowance"] is False

    # a room with a median but no quartiles: the allowance is measured from the median
    m = snapshot()[("E2", "room")]
    assert m["low_sample"] == "0" and m["p25_rent_pcm"] == ""
    median = int(m["median_rent_pcm"])
    soft = room(round(median * 1.28), "E2")
    assert soft["method"] == "median" and soft["verdict"] == "well_above"
    assert soft["advert_allowance"] is True and soft["verdict_tone"] == "neutral"
    hard = room(round(median * 1.40), "E2")
    assert hard["verdict"] == "well_above" and hard["advert_allowance"] is False
    assert hard["verdict_label"] == "Well above the local median" and hard["verdict_tone"] == "caution"

    # other rent types are untouched
    one = post(client, {"postcode": "E3", "rent": 1900, "bedroom_type": "1"}).json()["benchmark"]
    assert one["verdict"] == "above" and one["advert_allowance"] is False and one["verdict_tone"] == "caution"
    assert one["verdict_label"] == "Above the typical local range" and not any("bills included" in n for n in one["notes"])
    fallback = post(client, E20).json()["benchmark"]
    assert fallback["verdict_tone"] == "neutral" and fallback["advert_allowance"] is False


def test_room_without_a_local_figure_uses_the_borough_room_figure(client):
    """E3 room: suppressed locally, so the Tower Hamlets room figure from the same release gives the verdict."""
    assert snapshot()[("E3", "room")]["low_sample"] == "1"
    d = post(client, {"postcode": "E3", "rent": 700, "bedroom_type": "room"}).json()
    b = d["benchmark"]
    assert b["available"] is True and b["verdict"] == "below" and b["outside_range_gbp"] == 700 - 770
    assert b["basis_bedrooms"] == "room" and b["area_label"] == "Tower Hamlets"
    assert b["local_rents"]["room"] is None and b["local_rents"]["1"] is not None   # E3's own figures still sent
    assert "Private rental market in London" in d["source"]["source"]
    assert d["context"] and len(d["checklist"]) >= 8


@pytest.mark.parametrize("factor,verdict", [(0.80, "below"), (1.00, "around"), (1.09, "around"),
                                            (1.20, "above"), (1.40, "well_above")])
def test_median_only_row_compares_with_the_median(client, factor, verdict):
    """E3 studio: a median but no quartiles, and a count of 10, so +/-10% bands and a small-sample note."""
    row = snapshot()[("E3", "studio")]
    assert row["low_sample"] == "0" and row["p25_rent_pcm"] == "" and row["sample_count"] == "10"
    median = int(row["median_rent_pcm"])
    b = post(client, {"postcode": "E3", "rent": round(median * factor), "bedroom_type": "studio"}).json()["benchmark"]
    assert b["level"] == "outward" and b["method"] == "median" and b["reference_rent_gbp"] == median
    assert b["p25_rent_gbp"] is None and b["p75_rent_gbp"] is None and b["outside_range_gbp"] is None
    assert b["verdict"] == verdict and "local median" in b["verdict_label"]
    assert b["small_sample"] is True and any("Small local sample" in n for n in b["notes"])


def test_missing_outward_cell_falls_back_to_the_borough_average(client):
    assert snapshot()[("E20", "3")]["low_sample"] == "1"
    d = post(client, E20).json()
    b = d["benchmark"]
    assert b["available"] is True and b["level"] == "borough" and b["method"] == "borough_mean"
    assert b["area_label"] == "Newham" and b["reference_rent_gbp"] == b["mean_rent_gbp"] == borough_mean("Newham", "3")
    assert b["median_rent_gbp"] is None and b["sample_count"] is None and b["small_sample"] is False
    assert b["difference_gbp"] == 2300 - b["mean_rent_gbp"]
    assert any("too few recorded 3-bed rents in E20" in n for n in b["notes"])
    assert "Price Index of Private Rents" in d["source"]["source"]


def test_app_still_works_without_the_snapshot_file(client, tmp_path):
    """The snapshot is optional: without it every check uses the borough average."""
    import shutil

    import main
    import rent_check

    for name in ("london_rents.csv", "london_boroughs.csv", "london_rents_meta.json",
                 "london_postcode_borough.parquet"):
        shutil.copy(ROOT / "data" / name, tmp_path / name)
    rs = rent_check.RentStore()
    rs.load(tmp_path)
    assert rs.loaded and rs.districts == {} and "FileNotFoundError" in rs.district_error
    d = rent_check.compute(main.store, main.normalize_postcode,
                           {"postcode": "E3 2AA", "rent": 1900, "rent_period": "pcm", "bedroom_type": "1"}, rs)
    b = d["benchmark"]
    assert b["level"] == "borough" and b["method"] == "borough_mean" and b["local_rents"] is None
    assert b["reference_rent_gbp"] == borough_mean("Tower Hamlets", "1") and b["notes"] == []
    assert rent_check.build_pdf(d, "test")[:5] == b"%PDF-"


@pytest.mark.parametrize("body", [
    {"postcode": "E3 2AA", "rent": 1750, "bedroom_type": "1"},                          # quartile range
    {"postcode": "E3", "rent": 1500, "bedroom_type": "studio"},                         # median only, two notes
    {"postcode": "N1", "rent": 300, "bedroom_type": "room"},                            # two warnings
    {"postcode": "E14", "rent": 1100, "bedroom_type": "room"},                          # room advert allowance
    {"postcode": "E20", "rent": 450, "rent_period": "pw", "bedroom_type": "3"},         # borough fallback, weekly
    {"postcode": "E3", "rent": 2400, "bedroom_type": "room"},                           # borough room, well above
    {"postcode": "E3 4PE", "rent": 1000, "bedroom_type": "room"},                       # borough room + nearby areas
    {"postcode": "E20", "rent": 1200, "bedroom_type": "studio"},                        # borough studio + nearby areas
    {"postcode": "EC2V 7HH", "rent": 1000, "bedroom_type": "room"},                     # no figure anywhere: no verdict
    {"postcode": "EC3N 1BL", "rent": 2500, "bedroom_type": "1"},                        # no benchmark at all
])
def test_tenant_pack_stays_on_two_pages(client, body):
    import main
    import rent_check

    ctx = main.run_rent_check({"rent_period": "pcm", **body})
    doc = rent_check._TenantDoc(ctx, "test attribution")
    pdf = doc.render()
    assert pdf[:5] == b"%PDF-" and doc.pdf.page_no() == 2
    assert doc.page1_end < 280          # page 1 content ends above the footer rule at 284 mm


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
                "ptal", "crime_per_year", "epc_efficiency", "pm25", "n_postcodes"}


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


def test_rent_form_defaults_to_one_bed_with_room_and_studio_below(client):
    html = client.get("/app").text
    form = html[html.index('id="rent-form"'):html.index('id="check-form"')]
    assert 'name="bedroom_type" value="1" class="chip-input sr-only" checked' in form
    assert form.count(" checked") == 1
    order = [form.index(f'name="bedroom_type" value="{v}"') for v in ("1", "2", "3", "4plus", "room", "studio")]
    assert order == sorted(order)
    assert form.count('<div class="chips') == 2             # sizes on one row, Room / Studio on the row below
    assert 'id="rr-range"' in html and 'id="rr-notes"' in html
    assert "ONS Private rental market in London (Apr 2025 – Mar 2026)" in html
    # inputs are 16px on phones so iOS Safari does not zoom the page (and clip its left edge) on focus
    assert ".field { @apply mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2.5 text-base" in html
