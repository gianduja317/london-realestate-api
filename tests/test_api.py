"""API smoke tests: free endpoints, x402 402 challenge and the RapidAPI proxy-secret bypass.

x402 is enabled against the public Base Sepolia facilitator (queried once at start-up), so these tests
need network access. Run from the repository root:  python -m pytest -q
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SECRET = "test-rapidapi-secret"
os.environ.update({
    "ENABLE_X402": "true",
    "X402_NETWORK": "base-sepolia",
    "X402_PAY_TO": "0x000000000000000000000000000000000000dEaD",
    "X402_FACILITATOR_URL": "https://x402.org/facilitator",
    "RAPIDAPI_PROXY_SECRET": SECRET,
})
for k in ("CDP_API_KEY_ID", "CDP_API_KEY_SECRET"):
    os.environ.pop(k, None)

from fastapi.testclient import TestClient  # noqa: E402

import main  # noqa: E402

BYPASS = {"X-RapidAPI-Proxy-Secret": SECRET}


@pytest.fixture(scope="module")
def client():
    with TestClient(main.app) as c:
        yield c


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
