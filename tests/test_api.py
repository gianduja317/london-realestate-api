"""API smoke tests: free endpoints, x402 402 challenge and the RapidAPI proxy-secret bypass.

Environment and the shared `client` fixture live in conftest.py (x402 enabled on Base Sepolia,
so these tests need network access). Run from the repository root:  python -m pytest -q
"""
from conftest import RAPIDAPI_SECRET

BYPASS = {"X-RapidAPI-Proxy-Secret": RAPIDAPI_SECRET}


def test_health_reports_official_sources(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok", body["database"]["error"]
    info = body["database"]["build_info"]
    assert info["year_max"] == 2026
    assert info["window_recent_3y"] == [2024, 2026]
    assert info["window_cagr_start"] == [2020, 2021] and info["window_cagr_end"] == [2025, 2026]
    publishers = " ".join(s["publisher"] for s in info["sources"])
    for name in ("HM Land Registry", "Office for National Statistics", "Housing, Communities",
                 "Environment, Food & Rural Affairs", "Transport for London", "Metropolitan Police"):
        assert name in publishers
    assert "rdata" not in r.text.lower()


def test_sample_is_free(client):
    r = client.get("/api/v1/london/sample")
    assert r.status_code == 200
    body = r.json()
    assert body["query"]["outward_code"] == "E20"
    assert body["investment_score"]["total_score"] is not None
    assert "Open Government Licence v3.0" in body["metadata"]["attribution"]


def test_score_requires_payment(client):
    r = client.get("/api/v1/london/score", params={"postcode": "E20 1EJ"}, headers={"Accept": "application/json"})
    assert r.status_code == 402
    assert "payment-required" in {k.lower() for k in r.headers}


def test_batch_requires_payment(client):
    r = client.post("/api/v1/london/batch", json={"postcodes": ["E20 1EJ"]}, headers={"Accept": "application/json"})
    assert r.status_code == 402


def test_wrong_proxy_secret_is_rejected(client):
    r = client.post("/api/v1/london/batch", json={"postcodes": ["E20 1EJ"]},
                    headers={"X-RapidAPI-Proxy-Secret": "wrong", "Accept": "application/json"})
    assert r.status_code == 402


def test_score_with_proxy_secret(client):
    r = client.get("/api/v1/london/score", params={"postcode": "SW1A 1AA"}, headers=BYPASS)
    assert r.status_code == 200
    body = r.json()
    assert body["query"]["outward_code"] == "SW1A"
    assert set(body["investment_score"]["sub_scores"]) == {
        "price_stability", "transport", "safety", "environment", "energy_efficiency"}


def test_batch_with_proxy_secret(client):
    r = client.post("/api/v1/london/batch", headers=BYPASS,
                    json={"postcodes": ["E20 1EJ", "SW1A 1AA", "INVALID", "ZZ9 9ZZ"]})
    assert r.status_code == 200
    s = r.json()["summary"]
    assert s["requested"] == 4 and s["scored"] == 2 and s["not_found"] == 2
    assert s["mean_score"] is not None


def test_invalid_postcode_is_422(client):
    r = client.get("/api/v1/london/score", params={"postcode": "INVALID"}, headers=BYPASS)
    assert r.status_code == 422


def test_ogl_attribution_in_discovery_docs(client):
    llms = client.get("/llms.txt").text
    assert "Open Government Licence v3.0" in llms
    assert "open-government-licence/version/3" in llms
    desc = client.get("/openapi.json").json()["info"]["description"]
    assert "Open Government Licence v3.0" in desc
    for text in (llms, desc):
        assert "rdata" not in text.lower()
