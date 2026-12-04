"""Free web app tests: /, /app, /web/lookup, /web/explore(.csv), rate limit, free/paid boundary."""
HTML = {"Accept": "text/html,application/xhtml+xml"}

# Anything that belongs to the paid Offer Pack must never reach the free page or free JSON.
PAID_MARKERS = ("pp_p25", "pp_p50", "pp_p75", "nb_p", "nb_confidence", "comparison", "range_gbp",
                "questions", "alternatives", "trend", "asking_price_per_sqm")


def test_root_serves_app_to_browsers_and_json_to_api_clients(client):
    r = client.get("/", headers=HTML)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert "London Property &amp; ESG Risk Checker" in r.text or "London Property & ESG Risk Checker" in r.text
    # trust strip: live build counts, not hard-coded marketing numbers
    for text in ("Sold transactions", "671,447", "London postcodes", "112,996", "Official UK Gov Open Data"):
        assert text in r.text, text
    assert "Not a formal RICS valuation or financial advice." in r.text
    assert "{{" not in r.text  # every template placeholder substituted

    j = client.get("/", headers={"Accept": "application/json"})
    assert j.status_code == 200 and j.json()["web_app"].endswith("/app")
    assert client.get("/").json()["name"]  # default (curl-style */*) stays JSON


def test_app_route_offers_free_beta_offer_pack(client):
    r = client.get("/app")
    assert r.status_code == 200 and ">Find an area<" in r.text and ">Check a home<" in r.text
    assert "compare 249 London areas side by side" in r.text and "get a free Offer Pack" in r.text
    assert "London Offer Pack" in r.text and "const PAYWALL = false;" in r.text and '"£7.99"' in r.text
    assert "/web/offer-pack.pdf" in r.text
    # retired: white-label field, one-page free PDF, blurred paywall rows
    assert "in-agency" not in r.text and "/web/report.pdf" not in r.text and "blurred" not in r.text
    assert "valuation report" not in r.text.lower()
    assert "{{" not in r.text and "Contains National Statistics data" in r.text
    assert ">London Property Intelligence</h1>" in r.text and "/static/hero-london.jpg" in r.text
    assert "postcode areas (e.g. E15, SW11) with 20+ sales since 2024" in r.text
    # explorer filters are plain-English chips; their names match the /web/explore.csv parameters
    assert 'data-preset="commute"' in r.text
    assert 'id="r-summary"' in r.text and "Good news" in r.text and "Worth checking" in r.text
    assert "Composite score" not in r.text and "London pct" not in r.text
    for name in ("max_price", "min_ptal", "min_epc", "max_crime", "min_cagr"):
        assert f'name="{name}"' in r.text, name
    assert "Min PTAL" not in r.text and "Min 5Y CAGR" not in r.text
    assert "Waking up server" in r.text and 'const CHECKOUT_URL = "";' in r.text
    assert 'const FEEDBACK_URL = "https://github.com/' in r.text


def test_feedback_url_can_be_overridden_or_hidden(client, monkeypatch):
    monkeypatch.setenv("FEEDBACK_URL", "https://forms.example.com/offer-pack")
    assert 'const FEEDBACK_URL = "https://forms.example.com/offer-pack";' in client.get("/app").text
    monkeypatch.setenv("FEEDBACK_URL", "javascript:alert(1)")  # non-https falls back to the default
    assert "javascript:" not in client.get("/app").text
    monkeypatch.setenv("FEEDBACK_URL", "off")
    assert 'const FEEDBACK_URL = "";' in client.get("/app").text


def test_lookup_is_area_level_only(client):
    r = client.get("/web/lookup", params={"postcode": "e15 1az", "asking_price": 450000, "floor_area": 60})
    assert r.status_code == 200
    d = r.json()
    assert d["outward_code"] == "E15" and d["market_level"] == "outward"
    for k in ("median_price_per_sqm_3y_gbp", "transactions_3y", "cagr_5y_pct", "composite_score", "ptal",
              "epc_efficiency", "crime_per_year", "imd_rank", "imd_decile"):
        assert k in d
    assert 1 <= d["imd_decile"] <= 10
    # plain-English comparisons: 0-100 scores against the rest of London
    ls = d["london_scores"]
    for k in ("transport", "safety", "energy", "growth", "cheaper_than_pct_of_areas"):
        assert ls[k] is None or 0 <= ls[k] <= 100, k
    assert ls["n_areas"] == 249
    # market figures are the outward code's (all property types), identical for any postcode in E15
    other = client.get("/web/lookup", params={"postcode": "E15"}).json()
    assert other["median_price_per_sqm_3y_gbp"] == d["median_price_per_sqm_3y_gbp"]
    # never the paid payload, never the Offer Pack figures, asking price is ignored
    body = r.text
    for marker in PAID_MARKERS:
        assert marker not in body, marker
    assert "investment_score" not in d and "metadata" not in d and "sub_scores" not in d


def test_lookup_errors(client):
    assert client.get("/web/lookup", params={"postcode": "NOT A PC"}).status_code == 422
    assert client.get("/web/lookup", params={"postcode": "ZZ9 9ZZ"}).status_code == 404


def test_explore_all_rows_free(client):
    r = client.get("/web/explore")
    assert r.status_code == 200
    d = r.json()
    assert d["total_matching"] == len(d["rows"]) == 249
    assert all(row["transactions_3y"] >= 20 for row in d["rows"])
    assert set(d["rows"][0]) == {"outward_code", "median_price_per_sqm", "ptal", "cagr_5y_pct",
                                 "epc_efficiency", "crime_per_year", "composite_score", "transactions_3y"}


def test_explore_csv(client):
    r = client.get("/web/explore.csv", params={"min_ptal": 4.5, "sort": "median_price_per_sqm", "order": "asc"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    lines = r.content.decode("utf-8-sig").splitlines()
    assert lines[0].startswith("outward_code,median_price_per_sqm,ptal")
    assert lines[1].startswith("E15,")  # cheapest high-PTAL outward code in the 2026 build


def test_explorer_and_csv_stay_free_with_paywall_on(client, monkeypatch):
    monkeypatch.setenv("PAYWALL_ENABLED", "true")
    assert len(client.get("/web/explore").json()["rows"]) == 249
    assert client.get("/web/explore.csv").status_code == 200
    page = client.get("/app").text
    assert "const PAYWALL = true;" in page and "const PAYMENTS_AVAILABLE = false;" in page


def test_old_report_pdf_route_removed(client):
    assert client.post("/web/report.pdf", json={"postcode": "E15 1AZ"}).status_code in (404, 405)


def test_rate_limit(client):
    codes = [client.get("/web/lookup", params={"postcode": "E15"}).status_code for _ in range(21)]
    assert codes[:20] == [200] * 20
    assert codes[20] == 429


def test_paid_routes_still_protected(client):
    assert client.get("/api/v1/london/score", params={"postcode": "E15 1AZ"},
                      headers={"Accept": "application/json"}).status_code == 402
    assert client.post("/api/v1/london/batch", json={"postcodes": ["E15 1AZ"]},
                       headers={"Accept": "application/json"}).status_code == 402


def test_hero_image_served_but_template_is_not(client):
    r = client.get("/static/hero-london.jpg")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert r.content[:2] == bytes([0xFF, 0xD8]) and len(r.content) < 250_000
    assert "max-age" in r.headers["cache-control"]
    assert client.get("/static/app.html").status_code == 404
