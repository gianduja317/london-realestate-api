"""Web app tests: /, /app, /web/lookup, /web/explore(.csv), /web/report.pdf, rate limit and paywall."""
import io

HTML = {"Accept": "text/html,application/xhtml+xml"}


def test_root_serves_app_to_browsers_and_json_to_api_clients(client):
    r = client.get("/", headers=HTML)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert "London Property &amp; ESG Risk Checker" in r.text or "London Property & ESG Risk Checker" in r.text
    assert "671,447 Sales" in r.text and "112,996 Postcodes" in r.text
    assert "Not a formal RICS valuation or financial advice." in r.text
    assert "{{" not in r.text  # every template placeholder substituted

    j = client.get("/", headers={"Accept": "application/json"})
    assert j.status_code == 200 and j.json()["web_app"].endswith("/app")
    assert client.get("/").json()["name"]  # default (curl-style */*) stays JSON


def test_app_route(client):
    r = client.get("/app")
    assert r.status_code == 200 and "Area Explorer" in r.text
    assert "valuation report" not in r.text.lower()


def test_lookup_summary_only(client):
    r = client.get("/web/lookup", params={"postcode": "e15 1az", "asking_price": 450000, "floor_area": 60})
    assert r.status_code == 200
    d = r.json()
    assert d["outward_code"] == "E15"
    for k in ("median_price_per_sqm_3y_gbp", "cagr_5y_pct", "composite_score", "ptal", "epc_efficiency",
              "crime_per_year", "imd_rank", "imd_decile"):
        assert k in d
    assert 1 <= d["imd_decile"] <= 10
    c = d["comparison"]
    assert c["asking_price_per_sqm_gbp"] == 7500
    assert c["diff_pct"] is not None
    # summary only: never the full paid payload
    assert "investment_score" not in d and "metadata" not in d and "sub_scores" not in d


def test_lookup_errors(client):
    assert client.get("/web/lookup", params={"postcode": "NOT A PC"}).status_code == 422
    assert client.get("/web/lookup", params={"postcode": "ZZ9 9ZZ"}).status_code == 404


def test_explore_all_rows_when_free(client):
    r = client.get("/web/explore")
    assert r.status_code == 200
    d = r.json()
    assert d["paywall"] is False
    assert d["total_matching"] == len(d["rows"]) == 249
    assert all(row["transactions_3y"] >= 20 for row in d["rows"])
    assert set(d["rows"][0]) >= {"outward_code", "median_price_per_sqm", "ptal", "cagr_5y_pct",
                                 "epc_efficiency", "crime_per_year", "composite_score"}


def test_explore_csv(client):
    r = client.get("/web/explore.csv", params={"min_ptal": 4.5, "sort": "median_price_per_sqm", "order": "asc"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    lines = r.content.decode("utf-8-sig").splitlines()
    assert lines[0].startswith("outward_code,median_price_per_sqm,ptal")
    assert lines[1].startswith("E15,")  # cheapest high-PTAL outward code in the 2026 build


def test_report_pdf(client):
    r = client.post("/web/report.pdf", json={"postcode": "KT2 5AA", "asking_price": 600000, "floor_area": 75,
                                             "prepared_by": "Agence Sørensen & Co · 런던"})
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
    assert r.content[:4] == b"%PDF"
    assert len(r.content) > 5000


def test_report_pdf_without_optional_fields(client):
    r = client.post("/web/report.pdf", json={"postcode": "E15 1AZ"})
    assert r.status_code == 200 and r.content[:4] == b"%PDF"


def test_rate_limit(client):
    codes = [client.get("/web/lookup", params={"postcode": "E15"}).status_code for _ in range(21)]
    assert codes[:20] == [200] * 20
    assert codes[20] == 429


def test_paywall_enforced_server_side(client, monkeypatch):
    monkeypatch.setenv("PAYWALL_ENABLED", "true")
    monkeypatch.setenv("STRIPE_CHECKOUT_URL", "https://checkout.stripe.com/test_placeholder")
    d = client.get("/web/explore", params={"min_ptal": 4.5, "sort": "median_price_per_sqm", "order": "asc"}).json()
    assert d["paywall"] is True
    assert len(d["rows"]) == 5 and d["total_matching"] > 5
    assert d["rows"][0]["outward_code"] == "E15"
    assert client.get("/web/explore.csv").status_code == 402
    r = client.post("/web/report.pdf", json={"postcode": "E15 1AZ"})
    assert r.status_code == 402 and r.json()["checkout_url"].startswith("https://checkout.stripe.com/")
    page = client.get("/app").text
    assert "const PAYWALL = true;" in page and "£4.99" in page


def test_paid_routes_still_protected(client):
    assert client.get("/api/v1/london/score", params={"postcode": "E15 1AZ"},
                      headers={"Accept": "application/json"}).status_code == 402
    assert client.post("/api/v1/london/batch", json={"postcodes": ["E15 1AZ"]},
                       headers={"Accept": "application/json"}).status_code == 402
