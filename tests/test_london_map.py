"""London map tests: the data file, the projection, the page wiring and the maps inside both PDFs."""
import json
import re
import sys
from pathlib import Path

import pytest

import london_map
import offer_pack
import rent_check

ROOT = Path(__file__).resolve().parents[1]
MAP_PATH = ROOT / "data" / "london_map.json"
OFFER = {"postcode": "SW11 1AA", "property_type": "house", "floor_area": 120, "asking_price": 1_500_000}
RENT = {"postcode": "E3", "rent": 1900, "bedroom_type": "1", "rent_period": "pcm"}


def _pages(pdf: bytes) -> int:
    return len(re.findall(rb"/Type\s*/Page(?![s\w])", pdf))


# ---------------------------------------------------------------------------
# Data file and projection
# ---------------------------------------------------------------------------
def test_map_file_is_small_official_and_complete():
    assert MAP_PATH.stat().st_size < 40_000                      # held in memory and sent to every visitor
    d = json.loads(MAP_PATH.read_text(encoding="utf-8"))
    assert d["meta"]["publisher"] == "Office for National Statistics"
    assert d["meta"]["licence"] == "Open Government Licence v3.0" and "OS data" in d["meta"]["attribution"]
    assert len(d["boroughs"]) == 33 and len({b["code"] for b in d["boroughs"]}) == 33
    assert all(b["code"].startswith("E09") and b["rings"] and len(b["rings"][0]) >= 6 for b in d["boroughs"])
    w, h = d["view"]["width"], d["view"]["height"]
    for b in d["boroughs"]:
        assert 0 < b["centre"][0] < w and 0 < b["centre"][1] < h
        for ring in b["rings"]:
            assert len(ring) % 2 == 0
            assert 0 <= min(ring[0::2]) and max(ring[0::2]) <= w and 0 <= min(ring[1::2]) and max(ring[1::2]) <= h
    assert len(d["river"]) >= 200                                # the Thames, traced from the gap between boroughs
    assert max(d["river"][0::2]) - min(d["river"][0::2]) > 0.5 * w


def test_projection_puts_known_places_in_the_right_part_of_london(client):
    m = london_map.maps
    assert m.loaded and m.error is None and m.health()["boroughs"] == 33
    cross, heathrow, e3 = m.project(51.5074, -0.1278), m.project(51.4700, -0.4543), m.project(51.5284, -0.0255)
    assert 0.35 * m.width < cross[0] < 0.55 * m.width and 0.35 * m.height < cross[1] < 0.55 * m.height
    assert heathrow[0] < 0.15 * m.width and heathrow[1] > cross[1]          # far west, a little south
    assert e3[0] > cross[0] and e3[1] < cross[1]                            # east and a little north
    assert m.project(55.95, -3.19) is None and m.project(None, 0.0) is None  # Edinburgh; no coordinates
    # one map unit is about 60 m, so London (about 58 km across) fills the width
    assert 15 < m.units_per_km < 19


def test_google_maps_link_names_only_the_area():
    url = london_map.google_maps_url("E3")
    assert url == "https://www.google.com/maps/search/?api=1&query=E3%2C+London%2C+UK"
    assert london_map.google_maps_url("Tower Hamlets").endswith("query=Tower+Hamlets%2C+London%2C+UK")


def test_missing_map_file_leaves_the_app_working(tmp_path):
    m = london_map.LondonMap()
    m.load(tmp_path)
    assert not m.loaded and "FileNotFoundError" in m.error
    assert m.project(51.5, -0.1) is None and m.draw(None, 0, 0, 50) == 0.0
    (tmp_path / london_map.MAP_FILE).write_text("{not json", encoding="utf-8")
    m.load(tmp_path)
    assert not m.loaded and m.error


def test_river_tracing_helpers():
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_london_map as b

    loops = b.trace_loops({(0, 0), (1, 0), (0, 1), (1, 1), (5, 5)})          # a 2 x 2 block and a lone cell
    big = max(loops, key=lambda lp: abs(b.ring_area(lp)))
    assert len(loops) == 2 and abs(b.ring_area(big)) == 4
    kept = set(b.simplify(big, 0.1))                             # the corners, plus at most the two anchor points
    assert {(0, 0), (0, 2), (2, 0), (2, 2)} <= kept and len(kept) <= 6 and len(kept) < len(big)
    assert b.ring_centroid([(0, 0), (2, 0), (2, 2), (0, 2)]) == (1.0, 1.0)


# ---------------------------------------------------------------------------
# Web app
# ---------------------------------------------------------------------------
def test_map_route_is_free_cached_and_not_rate_limited(client):
    import main

    assert not any("london-map" in p for p in main.PAID_PATHS)
    for _ in range(25):                                          # more than WEB_RATE_LIMIT_PER_MIN
        r = client.get("/web/london-map.json")
        assert r.status_code == 200
    assert r.headers["content-type"] == "application/json" and "max-age=86400" in r.headers["cache-control"]
    assert r.content == MAP_PATH.read_bytes()
    assert client.get("/health").json()["london_map"]["loaded"] is True


def test_responses_carry_the_point_for_the_map(client):
    import web

    web.limiter.reset()
    rows = client.get("/web/explore").json()["rows"]
    placed = [r for r in rows if london_map.maps.project(r["lat"], r["long"]) is not None]
    assert len(placed) == len(rows) == 249                       # every explorer area lands on the map
    look = client.get("/web/lookup", params={"postcode": "E3 4AA"}).json()
    assert london_map.maps.project(look["location"]["lat"], look["location"]["long"]) is not None
    rent = client.post("/web/rent-check", json=RENT).json()
    e3 = london_map.maps.project(rent["location"]["lat"], rent["location"]["long"])
    assert e3 is not None and rent["borough"]["code"] in {b["code"] for b in london_map.maps.boroughs}
    for near in rent["cheaper_boroughs"]["boroughs"]:            # the numbered boroughs exist on the map
        assert london_map.maps.centre_of(near["borough_code"]) is not None
    csv_head = client.get("/web/explore.csv").content.decode("utf-8-sig").splitlines()[0]
    assert "lat" not in csv_head.split(",")                      # the CSV download is unchanged


def test_page_has_a_map_in_all_four_places(client):
    import web

    web.limiter.reset()
    page = client.get("/app").text
    for host in ("explore-map", "rent-explore-map", "rr-map", "r-map"):
        for part in ("", "-card", "-legend", "-info"):
            assert f'id="{host}{part}"' in page
    assert "/web/london-map.json" in page and "google.com/maps/search/?api=1&query=" in page
    assert "ONS Local Authority District boundaries" in page     # source credit in the footer
    # links to Google Maps carry the area code or borough name, never the postcode typed into the form
    links = re.findall(r"place: ([\w.]+)", page) + re.findall(r"mapsAnchor\(([\w.]+),", page)
    assert links and set(links) <= {"d.outward_code", "r.outward_code", "r.borough_name", "name", "place", "l.place"}


# ---------------------------------------------------------------------------
# PDFs
# ---------------------------------------------------------------------------
def test_tenant_pdf_has_a_map_link_and_stays_on_two_pages(client):
    import main
    import web

    web.limiter.reset()
    ctx = web.deps.rent_fn(dict(RENT))
    doc = rent_check._TenantDoc(ctx, main.ATTRIBUTION)
    pdf = doc.render()
    assert _pages(pdf) == 2 and doc.page1_end < 284
    assert b"google.com/maps/search" in pdf                      # the clickable "Open E3 in Google Maps"
    assert b"E3%2C+London" in pdf and b"E3+4" not in pdf


@pytest.mark.parametrize("body", [
    OFFER,                                                                                  # cheaper areas: zoomed map
    {"postcode": "E15 1AZ", "property_type": "flat", "floor_area": 70, "asking_price": 450_000},   # none: all of London
])
def test_offer_pack_has_a_map_and_stays_on_three_pages(client, body):
    import main
    import web

    ctx = offer_pack.compute(web.deps.store, web.deps.normalize, {**body, "epc_rating": None, "tenure": None,
                                                                  "intent": None})
    assert london_map.maps.project(ctx["location"]["lat"], ctx["location"]["long"]) is not None
    for a in ctx["alternatives"]:
        assert london_map.maps.project(a["lat"], a["long"]) is not None
    doc = offer_pack._Doc(ctx, main.ATTRIBUTION)
    pdf = doc.render()
    assert _pages(pdf) == 3 and doc.page2_end < 284
    assert b"google.com/maps/search" in pdf


def test_pdfs_are_built_without_the_map(client, monkeypatch):
    import main
    import web

    web.limiter.reset()
    monkeypatch.setattr(london_map, "maps", london_map.LondonMap())      # as if data/london_map.json were missing
    tenant = rent_check.build_pdf(web.deps.rent_fn(dict(RENT)), main.ATTRIBUTION)
    assert _pages(tenant) == 2 and b"google.com/maps" not in tenant
    ctx = offer_pack.compute(web.deps.store, web.deps.normalize, {**OFFER, "epc_rating": None, "tenure": None,
                                                                  "intent": None})
    offer = offer_pack.build_pdf(ctx, main.ATTRIBUTION)
    assert _pages(offer) == 3 and b"google.com/maps" not in offer
    assert client.get("/web/london-map.json").status_code == 404
