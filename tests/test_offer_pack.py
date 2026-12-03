"""London Offer Pack: data build outputs, engine, PDF route, payment gating."""
import re
from pathlib import Path

import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]
BODY = {"postcode": "E15 2FF", "property_type": "flat", "floor_area": 60, "asking_price": 450000}


def _pages(pdf: bytes) -> int:
    return len(re.findall(rb"/Type\s*/Page(?![s\w])", pdf))


# ---------------------------------------------------------------------------
# Build outputs
# ---------------------------------------------------------------------------
def test_summary_parquet_has_offer_pack_columns():
    schema = pq.read_schema(ROOT / "data" / "london_summary.parquet")
    for t in ("flat", "house"):
        for c in ("pp_p25", "pp_p50", "pp_p75", "n_tx_3y", "tfarea_median", "nb_p25", "nb_p50", "nb_p75",
                  "nb_n_sales", "nb_n_postcodes", "nb_radius_m", "nb_confidence", "nb_is_fallback"):
            assert f"{c}_{t}" in schema.names
    assert "share_newbuild" in schema.names
    # aggregates only: the sole string columns are the level/key/outward identifiers
    strings = {f.name for f in schema if str(f.type) == "string"}
    assert strings == {"level", "key", "outward"}


def test_trend_parquet():
    t = pq.read_table(ROOT / "data" / "london_trend.parquet")
    assert t.column_names == ["level", "key", "ptype", "year", "median_priceper", "n"]
    d = t.to_pydict()
    assert set(d["ptype"]) == {"all", "flat", "house"}
    assert min(d["year"]) == 2019 and max(d["year"]) == 2026
    assert ("london", "LONDON") in set(zip(d["level"], d["key"]))


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def engine(client):
    import main
    import offer_pack

    return lambda **kw: offer_pack.compute(main.store, main.normalize_postcode, {**BODY, **kw})


def test_engine_range_and_position(engine):
    c = engine()
    b, r = c["benchmark"], c["range_gbp"]
    assert b["p25"] <= b["p50"] <= b["p75"]
    assert r["low"] <= r["mid"] <= r["high"]
    assert c["confidence"]["label"] in ("strong", "moderate", "limited") and c["confidence"]["reason"]
    assert c["asking_price_per_sqm"] == 7500
    assert c["position"]["band"] in ("below", "lower_half", "upper_half", "above")
    assert c["price_per_sqm_table"][0]["basis"] == "This postcode, E15 2FF"
    assert c["benchmark"]["fallback"] is False and c["benchmark"]["n_sales"] >= 15
    assert c["trend"]["series"]["london"], "London trend series missing"


def test_engine_questions_are_questions(engine):
    for kw in ({}, {"property_type": "house", "floor_area": 140, "asking_price": 900000},
               {"epc_rating": "E", "tenure": "leasehold", "intent": "let"}):
        qs = engine(**kw)["questions"]
        assert 6 <= len(qs) <= 10
        assert all(q["question"].endswith("?") for q in qs)


def test_engine_lease_and_epc_rules(engine):
    c = engine(epc_rating="E", tenure="leasehold", intent="let")
    topics = {q["topic"] for q in c["questions"]}
    assert {"Lease", "Energy", "Letting"} <= topics
    assert c["epc_box"] is True
    assert engine(property_type="house", epc_rating="B", tenure="freehold", intent="live")["epc_box"] is False


def test_engine_alternatives_are_cheaper(engine):
    import main
    import offer_pack

    for kw, outward in (({}, "E15"), ({"postcode": "KT2 5DP", "property_type": "house", "floor_area": 120,
                                       "asking_price": 1250000}, "KT2")):
        c = engine(**kw)
        t = c["type"]
        base = main.store.get("outward", outward)[f"pp_p50_{t}"]
        assert c["alternatives_base_p50"] == base  # outward-to-outward, not the nearby benchmark
        assert len(c["alternatives"]) <= 5
        for a in c["alternatives"]:
            assert a["outward_code"] != outward
            assert a["median_price_per_sqm"] < base and a["saving_gbp"] >= 0
            assert a["distance_km"] is not None and a["distance_km"] <= offer_pack.ALT_MAX_KM
    assert engine(postcode="KT2 5DP", property_type="house")["alternatives"], "expected cheaper areas near KT2"


def test_engine_questions_put_legal_and_safety_first(engine):
    c = engine(epc_rating="G", tenure="leasehold", intent="let")
    assert c["epc_let_blocked"] is True and c["epc_box"] is True
    qs = c["questions"]
    assert [q["priority"] for q in qs] == sorted(q["priority"] for q in qs)
    assert qs[0]["topic"] == "Energy" and "PRS Exemptions Register" in qs[0]["question"]
    top = {q["topic"] for q in qs if q["priority"] == 1}
    assert {"Energy", "Price", "Tenancy", "Compliance", "Lease", "Building safety"} <= top
    assert "11 m or 5 storeys" in next(q["question"] for q in qs if q["topic"] == "Building safety")
    assert any("section 21" in q["why"] for q in qs if q["topic"] == "Tenancy")
    assert any("£250" in q["question"] for q in qs if q["topic"] == "Lease")
    assert engine(epc_rating="E", intent="let")["epc_let_blocked"] is False
    assert engine(epc_rating="G", intent="live")["epc_let_blocked"] is False


def test_engine_high_value_and_disclosure_questions(engine):
    hv = engine(postcode="KT2 5DP", property_type="house", floor_area=260, asking_price=2_400_000)
    assert any(q["topic"] == "Tax" and q["priority"] == 1 for q in hv["questions"])
    assert any(q["topic"] == "Disclosure" and "Parts A to C" in q["question"] for q in hv["questions"])
    assert not any(q["topic"] == "Tax" for q in engine()["questions"])
    assert not any(q["topic"] in ("Tenancy", "Compliance") for q in engine(intent="live")["questions"])


def test_engine_outward_fallback_for_postcode_without_sales(engine):
    c = engine(postcode="E15 1AZ")  # valid postcode, no 2019-2026 sales: outward quartiles, limited evidence
    assert c["benchmark"]["fallback"] is True and c["confidence"]["label"] == "limited"
    assert c["confidence"]["reason"].startswith("There are no recorded sales at E15 1AZ")
    assert c["price_per_sqm_table"][0]["basis"].startswith("Outward-code fallback")
    assert any(q["topic"] == "Evidence" for q in c["questions"])


def test_engine_rejects_outward_only(engine):
    import offer_pack

    with pytest.raises(offer_pack.OfferPackError):
        engine(postcode="E15")


# ---------------------------------------------------------------------------
# Route + payment gating
# ---------------------------------------------------------------------------
def test_offer_pack_pdf_free_beta(client):
    r = client.post("/web/offer-pack.pdf", json={**BODY, "epc_rating": "D", "tenure": "leasehold", "intent": "let"})
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "application/pdf" and r.headers["x-access-mode"] == "free_beta"
    assert r.content[:4] == b"%PDF" and _pages(r.content) == 3


def test_offer_pack_pdf_house_minimal(client):
    r = client.post("/web/offer-pack.pdf", json={"postcode": "KT2 5DP", "property_type": "house",
                                                 "floor_area": 110, "asking_price": 850000})
    assert r.status_code == 200 and _pages(r.content) == 3


@pytest.mark.parametrize("bad", [
    {"property_type": None}, {"floor_area": None}, {"asking_price": None}, {"floor_area": 5},
    {"property_type": "bungalow"}, {"epc_rating": "Z"}, {"postcode": "E15"}, {"postcode": "NOT A PC"},
])
def test_offer_pack_validation(client, bad):
    body = {k: v for k, v in {**BODY, **bad}.items() if v is not None}
    assert client.post("/web/offer-pack.pdf", json=body).status_code == 422


def test_offer_pack_unknown_area(client):
    assert client.post("/web/offer-pack.pdf", json={**BODY, "postcode": "ZZ9 9ZZ"}).status_code == 404


def test_offer_pack_locked_without_provider(client, monkeypatch):
    monkeypatch.setenv("PAYWALL_ENABLED", "true")
    monkeypatch.setenv("CHECKOUT_URL", "https://example.com/checkout")
    r = client.post("/web/offer-pack.pdf", json={**BODY, "payment_token": "anything"})
    assert r.status_code == 402
    j = r.json()
    # no provider can verify a purchase, so no pay link may be shown
    assert j["payments_available"] is False and j["checkout_url"] is None
    assert "example.com/checkout" not in client.get("/app").text
    assert j["price_label"] == "£7.99"
    assert client.post("/web/checkout", json={}).status_code == 503


def test_offer_pack_with_registered_provider(client, monkeypatch):
    import payments

    class _TestProvider:  # test double: verifies a single known token
        name = "test"

        def create_checkout(self, product, metadata):
            return "https://pay.example.com/session/123"

        def verify(self, token, product):
            return token == "paid-token" and product == payments.OFFER_PACK

    monkeypatch.setitem(payments._REGISTRY, "test", _TestProvider)
    monkeypatch.setenv("PAYWALL_ENABLED", "true")
    monkeypatch.setenv("PAYMENT_PROVIDER", "test")
    assert client.post("/web/offer-pack.pdf", json={**BODY, "payment_token": "wrong"}).status_code == 402
    assert client.post("/web/offer-pack.pdf", json=BODY).status_code == 402
    ok = client.post("/web/offer-pack.pdf", json={**BODY, "payment_token": "paid-token"})
    assert ok.status_code == 200 and ok.headers["x-access-mode"] == "paid"
    assert client.post("/web/checkout", json={}).json()["checkout_url"].startswith("https://pay.example.com/")
    monkeypatch.setenv("CHECKOUT_URL", "https://example.com/checkout")
    assert client.post("/web/offer-pack.pdf", json=BODY).json()["checkout_url"] == "https://example.com/checkout"


def test_checkout_not_needed_in_free_beta(client):
    assert client.post("/web/checkout", json={}).status_code == 409


def test_health_reports_offer_pack(client):
    op = client.get("/health").json()["offer_pack"]
    assert op["trend_loaded"] is True and op["paywall_enabled"] is False and op["payment_provider"] is None
