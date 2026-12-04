"""Free web app tests: /, /app, /web/lookup, /web/explore(.csv), rate limit, free/paid boundary."""
import pytest

HTML = {"Accept": "text/html,application/xhtml+xml"}

# Anything that belongs to the paid Offer Pack must never reach the free page or free JSON.
PAID_MARKERS = ("pp_p25", "pp_p50", "pp_p75", "nb_p", "nb_confidence", "comparison", "range_gbp",
                "questions", "alternatives", "trend", "asking_price_per_sqm")


def test_root_serves_app_to_browsers_and_json_to_api_clients(client):
    r = client.get("/", headers=HTML)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert "<title>London Property Intelligence — Free Buy &amp; Rent Checker</title>" in r.text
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
    # the explorer asks for a budget and how much each factor matters (plain-English chips)
    assert 'data-preset="commute"' in r.text
    assert 'id="r-summary"' in r.text and "Good news" in r.text and "Worth checking" in r.text
    assert "Composite score" not in r.text and "London pct" not in r.text
    for name in ("max_price", "w_transport", "w_safety", "w_energy", "w_air", "w_trend", "w_price"):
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
                                 "epc_efficiency", "crime_per_year", "pm25", "composite_score", "transactions_3y",
                                 "lat", "long"}                       # lat / long: centre of the area, for the map


def test_find_an_area_ranks_by_priorities_not_thresholds(client):
    """Both forms ask for a Low / Medium / High priority per factor; only the buyer's budget rules an area out."""
    page = client.get("/app").text
    buy = page.split('id="filter-form"')[1].split("</form>")[0]
    rent = page.split('id="rent-filter-form"')[1].split("</form>")[0]
    for form, factors in ((buy, ("transport", "safety", "energy", "air", "trend", "price")),
                          (rent, ("transport", "safety", "energy", "air", "price"))):
        for f in factors:
            assert form.count(f'name="w_{f}"') == 3, f               # Low (not counted, the default) / Medium / High
            assert f'name="w_{f}" value="0" class="chip-input sr-only" checked' in form, f
        assert form.count('name="w_') == 3 * len(factors)
        assert "Your priorities" in form and "anything left on Low is not counted" in form
        for value, label in enumerate(("Low", "Medium", "High")):
            assert form.count(f'value="{value}" class="chip-input sr-only"{" checked" if value == 0 else ""}>'
                              f'<span class="chip">{label}</span>') == len(factors), label
    for old in ("min_ptal", "min_epc", "max_crime", "min_cagr", "Fair or better", ">Any<", "Not important"):
        assert old not in page, old                                   # the old threshold chips are gone
    assert 'name="max_price"' in buy                                  # the budget is still a ceiling
    assert 'id="th-match"' in page and 'id="th-rmatch"' in page
    # the rows carry every figure the ranking uses, and the notes for the CSV the page builds itself
    d = client.get("/web/explore").json()
    air = [r["pm25"] for r in d["rows"] if r["pm25"] is not None]
    assert len(air) >= 240 and all(5 < v < 20 for v in air)
    assert any("Open Government Licence" in n for n in d["csv_notes"])
    b = client.get("/web/explore-boroughs").json()
    assert all(5 < r["pm25"] < 20 for r in b["rows"])
    assert any("Office for National Statistics" in n for n in b["csv_notes"])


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


# ---- title and link-preview metadata (Open Graph + Twitter Card) -------------------
TITLE = "London Property Intelligence — Free Buy &amp; Rent Checker"
DESCRIPTION = ("Check London asking prices &amp; rents against official UK Land Registry, ONS, EPC, crime &amp; TfL "
               "data. Compare 249 areas or 32 boroughs and download a free PDF pack.")


def _jpeg_size(data: bytes):
    import struct
    i = 2
    while i < len(data):
        marker, length = data[i + 1], struct.unpack(">H", data[i + 2:i + 4])[0]
        if marker in (0xC0, 0xC1, 0xC2):
            h, w = struct.unpack(">HH", data[i + 5:i + 9])
            return w, h
        i += 2 + length
    raise AssertionError("no JPEG frame header")


def test_share_metadata(client):
    import re
    for path in ("/app", "/"):
        text = client.get(path, headers=HTML).text
        assert f"<title>{TITLE}</title>" in text
        for tag in (f'<meta property="og:title" content="{TITLE}">', f'<meta name="twitter:title" content="{TITLE}">',
                    f'<meta name="description" content="{DESCRIPTION}">',
                    f'<meta property="og:description" content="{DESCRIPTION}">',
                    f'<meta name="twitter:description" content="{DESCRIPTION}">',
                    '<meta name="twitter:card" content="summary_large_image">',
                    '<meta property="og:type" content="website">',
                    '<meta property="og:url" content="http://testserver/">',
                    '<link rel="canonical" href="http://testserver/">'):
            assert tag in text, tag
        og = re.search(r'<meta property="og:image" content="([^"]+)">', text).group(1)
        tw = re.search(r'<meta name="twitter:image" content="([^"]+)">', text).group(1)
        assert og == tw == "http://testserver/static/hero-london.jpg"      # absolute, same host as the page

    # the image the tags point to: served, a JPEG, under 1 MB, about 16:9, and the declared size is the real one
    img = client.get("/static/hero-london.jpg")
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg" and len(img.content) < 1_000_000
    w, h = _jpeg_size(img.content)
    assert w >= 1200 and h >= 630 and 1.7 <= w / h <= 1.95
    assert f'<meta property="og:image:width" content="{w}">' in text
    assert f'<meta property="og:image:height" content="{h}">' in text


def test_share_urls_follow_public_base_url(client, monkeypatch):
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://example.test/")
    text = client.get("/app").text
    assert '<meta property="og:image" content="https://example.test/static/hero-london.jpg">' in text
    assert '<meta property="og:url" content="https://example.test/">' in text
    assert "testserver" not in text


@pytest.mark.parametrize("ua", ["facebookexternalhit/1.1", "Twitterbot/1.0", "kakaotalk-scrap/1.0",
                                "Mozilla/5.0 (compatible; redditbot/1.0)", "Slackbot-LinkExpanding 1.0"])
def test_root_serves_preview_crawlers_the_page(client, ua):
    r = client.get("/", headers={"User-Agent": ua, "Accept": "*/*"})
    assert r.headers["content-type"].startswith("text/html") and 'property="og:image"' in r.text
    # ordinary API clients are unaffected
    assert client.get("/", headers={"User-Agent": "curl/8.5", "Accept": "*/*"}).json()["name"]
