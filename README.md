# London Real Estate & ESG Risk Scoring API

Pay-per-call London residential property intelligence for AI agents and institutional users.
For any London postcode the API returns transaction-based market metrics, location and ESG risk
indicators, and a deterministic 0-100 investment score, built entirely on official UK government open
data published under the Open Government Licence: HM Land Registry Price Paid Data (2019-2026), MHCLG EPC
certificates, the ONS Postcode Directory, the English Indices of Deprivation 2025, DEFRA PM2.5, police.uk
recorded crime and TfL PTAL.

Production is live on Base Mainnet (`eip155:8453`) at **$0.05 USDC per successful call**. Invalid postcodes (422) and missing records (404) are never charged. Payments use the [x402](https://x402.org) protocol (v2).

```
london-realestate-api/
├── scripts/
│   ├── build_from_official_uk_data.py  # downloads official open data -> data/london_summary.parquet
│   └── generate_rankings.py            # regenerates LONDON_BOROUGH_RANKINGS.md
├── main.py               # FastAPI app: free/paid routers, x402 middleware, agent discovery
├── web.py                # web app routes (/app, /web/*), rate limit, free/paid boundary
├── offer_pack.py         # London Offer Pack engine + 3-page PDF (fpdf2)
├── payments.py           # provider-neutral paywall / checkout / verification layer
├── static/               # app.html + DejaVu Sans fonts for the PDF
├── scoring.py            # deterministic scoring engine (0-100, London-wide percentile)
├── LONDON_BOROUGH_RANKINGS.md # outward-code market, growth and ESG score tables
├── requirements.txt      # what the app needs, as version ranges; applies constraints.txt
├── constraints.txt       # exact version of every installed package (written by scripts/update_constraints.py)
├── requirements-build.txt # offline data build only (pandas, scipy, openpyxl)
├── render.yaml           # Render.com Blueprint (free tier)
├── README.md
└── data/
    ├── london_summary.parquet # postcode + outward aggregates; build_info embedded in the Parquet metadata
    ├── london_trend.parquet   # median £/m² by outward code x year x type (Offer Pack trend chart)
    └── raw_official/          # downloaded source files (git-ignored)
```

## Free preview

Try the live E20 1EJ result without a wallet:

```bash
curl https://london-realestate-api.onrender.com/api/v1/london/sample
```

## Web app: London Property & ESG Risk Checker

Open [`/app`](https://london-realestate-api.onrender.com/app) in a browser. Browsers that open `/` get
the same app, while API clients (no `text/html` in `Accept`) still get the JSON index.

- **Postcode Check (free):** area-level figures only. Market cards use the outward code across all
  property types (median £/m² 2024-2026, priced sales, 5-year CAGR); location cards use the unit postcode
  (composite score, PTAL, EPC efficiency, annual crime, IoD2025 decile).
- **London Offer Pack (£7.99; free while in beta):** a 3-page PDF for one home, from the postcode,
  flat/house, floor area and asking price (EPC rating, tenure and live/let are optional).
  1. *Offer range:* the typical range for similar homes sold nearby (nearby P25-P75 £/m² × floor area),
     where the asking price sits, an evidence label (strong / moderate / limited) with its reason, a
     warning when an F or G home is to be let, and a £/m² table.
  2. *Market context:* yearly £/m² for flats and houses in the outward code vs London, London percentiles
     for the location, and up to five cheaper outward codes within 10 km with similar PTAL, crime and EPC
     (savings compare outward-code medians).
  3. *Questions for the estate agent:* 6-10 questions chosen by rules (price position, floor area, lease,
     EPC, new-build share, market trend, evidence, crime), the planned minimum EPC C for rented homes from
     1 October 2030 (£10,000 cost cap, subject to Parliament), method and limits.
- **Area Explorer (free):** the 249 outward codes with at least 20 recent priced sales. You set a budget and
  a Low / Medium / High priority for transport, safety, energy efficiency, air quality, price trend and a
  lower price; areas are ranked by a Match score for those priorities. You can sort any column and download
  the list on screen as CSV. See "Find an area: your priorities" below.

The paid figures (property-type quartiles, nearby benchmark, asking-price position, trend, alternatives and
questions) are computed only when the PDF is generated. They are never sent to the page, hidden or blurred.
Every figure is an aggregate: no address, individual sale or listing appears in the app or the PDF.

The app uses free endpoints that are separate from the paid API: `GET /web/lookup`, `GET /web/explore`,
`GET /web/explore.csv` and `POST /web/offer-pack.pdf`. They are rate-limited per client IP to
`WEB_RATE_LIMIT_PER_MIN` requests per minute (default 20).

**Payments.** `payments.py` decides access in one place. With `PAYWALL_ENABLED=false` (default, Free Beta)
the Offer Pack is generated for everyone. With `PAYWALL_ENABLED=true` it needs a payment provider:
implement the `PaymentProvider` protocol (`create_checkout`, `verify`) for Stripe, Lemon Squeezy or
another provider, register it with `register_provider`, and set `PAYMENT_PROVIDER`. No provider ships in
this repository, so with the paywall on and none configured the PDF returns HTTP 402 with no pay link
(`CHECKOUT_URL` is only exposed once a provider is registered) and `POST /web/checkout` returns 503.
After a download the web app shows a feedback link (`FEEDBACK_URL`, default: a GitHub issue; `off` hides it). Offer Packs are for information
only and are not a formal RICS valuation or financial advice. PDFs use the bundled DejaVu Sans font
(`static/fonts/`, DejaVu font licence).

### Rent Check (Buy | Rent toggle)

On the "Check a home" tab, **Rent** compares a rent with rents officially recorded in that area. Inputs:
postcode, rent with a `pcm | pw` switch (weekly rent is converted with × 52 ÷ 12) and rent type (1-bed to
4+ bed, room, studio; 1-bed is the default). Output: a verdict, area context (transport, recorded crime,
EPC, deprivation), up to three boroughs within 10 km with a lower average, deposit and rent-in-advance
limits worked out for that rent, a renters' rights checklist for England (Renters' Rights Act 2025, Tenant
Fees Act 2019), and a free 2-page Tenant Check Pack PDF.

The benchmark is chosen in this order:

1. **Outward code** (`data/london_rent_snapshot_outward.csv`, built by `scripts/ingest_rent_districts.py`
   from the ONS "Private rental market in London" release): the exact `(outward code, rent type)` row when
   `low_sample` is 0. With published quartiles the verdict is below / within / above the typical range
   (25th to 75th percentile); with a median only it uses ±10% bands around the median. A `sample_count` of
   10 (ONS rounds to the nearest 10) adds a small-sample note.
2. **Borough average** (`data/london_rents.csv`, ONS Price Index of Private Rents) for 1, 2, 3 and 4+
   bedrooms when the outward code has no usable row: within ±10% = around average, above 10% = above,
   above 25% = well above.
3. **Room or studio with no local row: the borough from the same release**
   (`data/london_rent_snapshot_borough.csv`, the borough table of the same ONS workbook, built by the same
   script). Same data and method as rule 1, so the verdict works the same way, with `benchmark.level` =
   `borough_recorded`, the borough's six rent types in `benchmark.borough_recorded_rents` and a note saying
   the outward code had too few rents. Room figures exist for 32 of 33 boroughs (not the City of London) and
   studio figures for all 33. Never blended with the Price Index of Private Rents.
   Up to four outward codes within 5 km that do have a figure for that type are listed alongside
   (`nearby_local`, nearest first, unadjusted, numbered on the map).
4. **Room or studio with no figure in the outward code or the borough**: no verdict. The result says so,
   keeps the `nearby_local` list, and for scale gives a whole 1-bed home's rent in the same outward code (or
   the borough 1-bed average) in `benchmark.size_reference`; your rent is not marked on whole-home figures.

The rent form has a short "Room, studio or 1-bed: not sure which?" explainer under the rent-type chips (a
room is in a shared home, en-suite or not; a studio is self-contained but one room; a 1-bed has a separate
bedroom).

Borough averages cover whole 1- to 4+ bedroom homes only, so a room or studio never gets the "nearby
boroughs with a lower average" list (`cheaper_boroughs.skipped` says why).

Rooms get one extra rule. Advertised room rents usually include bills and sit above ONS recorded rents (in a
December 2026 check against published advert averages for 51 postcodes, adverts were typically 18% above the
ONS median). So a room up to 30% above the recorded range (or median) keeps the verdict `above` but is
labelled "Above recorded rents, usual for a room advert" in a neutral colour, with a note; beyond 30% the
normal wording applies. The published figures are not changed (`benchmark.advert_allowance`,
`benchmark.verdict_tone`).

The two ONS series are not comparable (different samples and methods), so the figures are shown as
published, never blended or uprated, each labelled with its own period. The local figures are rents
actually agreed over 12 months, including existing tenancies, so the page notes that current asking rents
may be higher. If the snapshot file is missing the app still starts and every check uses the borough
average. The Buy result also shows a rough gross yield: the borough 2-bed average rent
against the area's median price for a 70 m² home, before costs and tax.

"Find an area" has the same Buy | Rent switch (one choice for both tabs). Buy lists outward codes. Rent
compares the 32 boroughs that have an ONS figure: average rent for the chosen size (1 to 4+ bedrooms), a
rent budget with a `pcm | pw` switch, and the same importance chips as Buy. Boroughs over budget stay
visible with a badge (within budget / up to 10% over / over) and are listed after those within it.
Transport (PTAL), recorded crime, EPC and PM2.5 are simple means over each borough's postcodes in the
summary data, computed once per start-up from arrays already in memory. The City of London is left out
with a note because ONS publishes no average rent for it.

#### Find an area: your priorities

The form does not ask for minimum levels. For each factor a visitor sets a priority of Low, Medium or High,
and the list is ranked by a **Match** score. Every factor starts on Low, which means it is not counted:

- Each factor is turned into a standing from 0 (the worst of the listed areas) to 100 (the best): more
  public transport, less recorded crime, a higher EPC score, less PM2.5, a faster 5-year price rise (Buy
  only) and a lower price per m² (Buy) or a lower average rent for the chosen size (Rent).
- Match is the average standing of the factors set to Medium or High, with High counted twice. A counted
  factor where an area is in the bottom third is named under its score ("weaker on safety").
- Match never removes an area. In Buy the budget is the only cut: areas whose typical price for the chosen
  home size is above it are left out. In Rent nothing is left out; boroughs within budget come first.
- With everything on Low, Buy lists the areas closest to the budget first, so a larger budget shows what it
  newly reaches (no budget: highest overall score first). Rent lists the lowest rent first.
- The quick-start buttons set a ready-made mix (for example Best value = lower price High, transport
  Medium).

The ranking runs in the browser on the rows `/web/explore` and `/web/explore-boroughs` already return, and
the Download CSV button writes the rows on screen in the same order (with a `match` column when a priority
is set). The `/web/explore.csv` and `/web/explore-boroughs.csv` routes still exist with their `min_` /
`max_` parameters for direct use.

Refresh the rent data monthly (needs `requirements-build.txt`; ONSPD must already be in `data/raw_official/`):

```powershell
.\.venv-build\Scripts\python scripts\ingest_rents.py
```

It writes `data/london_rents.csv`, `data/london_boroughs.csv`, `data/london_postcode_borough.parquet`
and `data/london_rents_meta.json` (about 0.6 MB together; commit them). `GET /health` reports the loaded
rent period under `rent_check`.

Refresh the outward-code rents each quarter, when ONS publishes a new "Private rental market in London"
page (pass its address with `--page`):

```powershell
.\.venv-build\Scripts\python scripts\ingest_rent_districts.py --page <new ONS page URL>
```

It writes `data/london_rent_snapshot_outward.csv` and `data/london_rent_snapshot_meta.json` (about 90 KB;
commit them). `GET /health` reports them under `rent_check.local_rents`.

### London map

The page and both PDFs draw their own outline map of London: the 33 boroughs and the tidal Thames. There are
no map tiles and no map library, so nothing is requested from a third party until a visitor chooses to open
Google Maps.

| Where | What the map shows |
|---|---|
| Find an area, Buy | every postcode area as a dot; the first 5 in the table are numbered; tap a dot for its figures |
| Find an area, Rent | boroughs coloured by average rent against the budget; tap a borough for its figures |
| Rent Check and its PDF | the place searched, its borough, and the nearby boroughs with a lower average |
| Buy result | the place searched |
| Offer Pack PDF, page 2 | the home's area and the cheaper areas from the table, zoomed to fit them |

- **Boroughs are shapes, postcode areas are dots.** Borough boundaries are open data; postcode-district
  boundaries are not, so an area is marked at its centre (`lat` / `long` in `/web/explore` rows, and
  `location` in `/web/lookup` and the rent-check response).
- **Street detail is a link.** "Open E3 in Google Maps" and the `Map ↗` links in the tables carry only the
  area code or borough name, never the full postcode typed into a form.
- **The map is optional data.** Without `data/london_map.json` the page hides its map cards and the PDFs are
  laid out as before. `GET /health` reports it under `london_map`.

`data/london_map.json` (about 20 KB; commit it) is built offline from ONS "Local Authority Districts
(May 2026) Boundaries UK BSC" (Open Government Licence v3.0). Those boundaries stop at mean high water, so the
Thames is traced from the gap between the boroughs. Rebuild it when ONS publishes new boundaries (change
`SERVICE` in the script to the new layer):

```powershell
.\.venv-build\Scripts\python scripts\build_london_map.py --refresh
```

The download is kept in the git-ignored `data/raw_official/boundaries/`. The script needs Pillow, which is
already installed with fpdf2.

## Endpoints

| Method | Path | Access | Purpose |
|---|---|---|---|
| GET | `/app` (and `/` for browsers) | free | Web app |
| GET | `/web/lookup`, `/web/explore`, `/web/explore.csv` | free, rate limited | Web app data |
| GET | `/web/london-map.json` | free | Outline map of London drawn by the page (boroughs and the Thames) |
| POST | `/web/offer-pack.pdf` | £7.99 (free beta), rate limited | 3-page London Offer Pack PDF |
| GET | `/web/explore-boroughs`, `/web/explore-boroughs.csv` | free, rate limited | Borough explorer for renters (ONS average rents + borough means) |
| POST | `/web/rent-check`, `/web/tenant-pack.pdf` | free, rate limited | Rent Check data and 2-page Tenant Check Pack PDF |
| POST | `/web/checkout` | when the paywall is on | Start a checkout with the configured payment provider |
| GET | `/api/v1/london/sample` | free | Fixed sample for E20 1EJ |
| GET | `/health` | free | Service and dataset status |
| GET | `/.well-known/agent.json` | free | Agent card: capabilities, input/output, pricing, payment terms (alias: `/.well-known/agent-card.json`) |
| GET | `/llms.txt` | free | LLM-readable service description |
| GET | `/openapi.json`, `/docs` | free | OpenAPI specification and Swagger UI |
| GET | `/api/v1/london/score?postcode=E20 1EJ` | **paid (x402)** | Investment & ESG risk score |
| POST | `/api/v1/rent-check` | **paid (x402), same price as the score; free when `ENABLE_X402=false`** | Rent vs ONS local recorded rents (outward code) or the borough average, as JSON |
| POST | `/api/v1/london/batch` | **$1.00 USDC via x402; RapidAPI plan billing** | Score 1-500 portfolio postcodes in one request |

See the [London Borough / Outward-Code Rankings](LONDON_BOROUGH_RANKINGS.md) for data-backed top and bottom outward-code comparisons. The report ranks outward postal codes, not official borough boundaries.

### Portfolio batch scoring

Send 1-500 postcodes in one request. Valid entries return the same score object as the single-postcode endpoint; invalid and missing entries return an `input` and `error` object without failing the other items. Summary statistics cover successfully scored postcodes.

```bash
curl -X POST 'https://london-realestate-api.onrender.com/api/v1/london/batch' \
  -H 'Content-Type: application/json' \
  -d '{"postcodes":["E20 1EJ","SW1A 1AA","INVALID"]}'
```

The x402 price is **$1.00 USDC per batch**; single postcode scoring remains **$0.05 USDC per successful call**. For RapidAPI subscription billing, configure `RAPIDAPI_PROXY_SECRET` in Render and configure RapidAPI to send the same value as `X-RapidAPI-Proxy-Secret`. Only matching requests to paid score routes bypass x402. Keep the secret private.

For AI clients, install the optional [MCP server](mcp_server.py) dependencies with `pip install -r requirements-mcp.txt`; Render does not install these packages.

### Response (abridged)

```json
{
  "query": { "postcode": "E20 1EJ", "outward_code": "E20", "match_level": "postcode", "lat": 51.54, "long": -0.01 },
  "market_metrics": { "price_per_sqm_mean_3y_gbp": 0, "price_per_sqm_median_3y_gbp": 0, "cagr_5y_pct": 0, "transactions_3y": 0 },
  "esg_and_risk": { "epc_current_efficiency_mean": 0, "pm25_ug_m3": 0, "crime_total": 0, "ptal": 0, "imd": 0 },
  "investment_score": { "total_score": 71.5, "grade": "B", "london_percentile": 82.3, "sub_scores": {}, "data_coverage": 1.0 },
  "metadata": { "data_sources": [], "attribution": "...", "methodology": {}, "disclaimer": "..." }
}
```

`match_level`:

| Value | Meaning |
|---|---|
| `postcode` | Unit postcode with at least `MIN_TX_FOR_POSTCODE` (default 3) transactions in the recent window |
| `postcode_with_outward_fallback` | Unit postcode found but thinly traded: market metrics from the outward code, location/ESG metrics from the postcode; thin postcode sample included in `postcode_level_raw` |
| `outward_fallback` | Unit postcode not in the dataset: outward-code metrics |
| `outward` | Outward code queried (e.g. `E20`) |

## Scoring methodology

Every metric is percentile-ranked against all London unit postcodes, then weight-averaged.

| Sub-score | Weight | Components |
|---|---|---|
| Price Stability & Growth | 30% | 5-year CAGR 60% (higher is better), price dispersion IQR/median 40% (lower is better) |
| Public Transport Accessibility | 20% | PTAL (higher is better) |
| Crime & Deprivation Risk | 20% | total crime 60%, burglary 20% (lower is better), IMD 20% (direction auto-detected) |
| Air Quality | 15% | PM2.5 (lower is better) |
| Energy Efficiency | 15% | current EPC efficiency 80%, share of potential rating A/B 20% (higher is better) |

Missing components are excluded and weights re-normalised (`data_coverage`). Grades: A >= 80, B >= 65,
C >= 50, D >= 35, E < 35. IMD direction can be forced with `IMD_HIGHER_IS_BETTER=true|false`.

## x402 payments

The middleware is the official `x402` Python SDK and is attached **only to the routes of `score_router`**.

1. An unpaid request receives **HTTP 402** with the payment requirements (base64 JSON in the
   `PAYMENT-REQUIRED` header; browsers get an HTML paywall).
2. The client signs a USDC transfer authorisation (EIP-3009) and retries with the `PAYMENT-SIGNATURE` header.
3. The server asks the facilitator to **verify** the payment, runs the handler, and only for a 2xx
   response asks the facilitator to **settle** it on-chain. The settlement receipt is returned in the
   `PAYMENT-RESPONSE` header. Errors (404, 422, 5xx) are never charged.

| Variable | Default | Description |
|---|---|---|
| `ENABLE_X402` | `false` | Turn payments on |
| `X402_PAY_TO` | (required when enabled) | EVM wallet that receives USDC |
| `X402_NETWORK` | `base` | `base-sepolia` (testnet) or `base` (mainnet); CAIP-2 ids also accepted |
| `X402_PRICE_ATOMIC` | `50000` | Price in USDC atomic units (6 decimals): `50000` = $0.05 |
| `X402_FACILITATOR_URL` | `https://x402.org/facilitator` | Facilitator endpoint |
| `CDP_API_KEY_ID`, `CDP_API_KEY_SECRET` | - | If set, the Coinbase CDP facilitator is used (requires `pip install cdp-sdk`) |
| `X402_MAX_TIMEOUT_SECONDS` | `60` | Validity window of a payment authorisation |
| `PUBLIC_BASE_URL` | Render's `RENDER_EXTERNAL_URL` | Public URL used in discovery documents and in link previews (`og:url`, `og:image`); without it the page uses the host being visited |
| `RAPIDAPI_PROXY_SECRET` | - | Optional shared secret for RapidAPI proxy requests; configure as a Render dashboard secret (`sync: false`) |

**Testnet vs mainnet.** The default `x402.org` facilitator is intended for Base Sepolia. For Base mainnet,
set `X402_NETWORK=base`, create a Coinbase Developer Platform API key, set `CDP_API_KEY_ID` /
`CDP_API_KEY_SECRET`, and add `cdp-sdk` to `requirements.txt` (or point `X402_FACILITATOR_URL` at another
facilitator that supports Base mainnet). At start-up the server queries the facilitator's `/supported`
endpoint and refuses to start if the configured network is not supported, so a misconfiguration
cannot silently accept unpaid traffic.

## Local run (Windows PowerShell)

```powershell
cd london-realestate-api
py -3 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

# free mode
python -m uvicorn main:app --host 127.0.0.1 --port 8000

# paid mode on testnet
$env:ENABLE_X402 = "true"
$env:X402_PAY_TO = "0xYourWalletAddress"
$env:X402_NETWORK = "base-sepolia"
$env:X402_PRICE_ATOMIC = "50000"
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs`, `http://127.0.0.1:8000/llms.txt` and
`http://127.0.0.1:8000/.well-known/agent.json`.

## Deploy to Render (free tier)

1. Push this folder to a GitHub repository, **including** `data/london_summary.parquet`.
   Do not commit `data/raw_official/` or virtual environments (both are git-ignored).
2. Render Dashboard > **New > Blueprint** > select the repository. Render reads `render.yaml`.
3. Enter `X402_PAY_TO` when prompted (leave the CDP keys empty for testnet) and apply.
4. Check `https://<service>.onrender.com/health` and `/.well-known/agent.json`.

Free instances sleep after inactivity; the first request after sleep can take 30-60 seconds.
Measured memory use is about 210-265 MB for ~190k postcodes, within the 512 MB free instance.

### Package versions are pinned

Every deploy runs `pip install -r requirements.txt`. That file applies `constraints.txt`, which lists the exact
version of every package (including `uvloop`, which only the Linux server installs), so a deploy
installs the same tested set each time. Without the pins a deploy installs whatever was released that day:
on 4 December 2026 a new `opentelemetry-api` release made every request fail, and the deploy never went live.

Packages therefore do not update by themselves, security fixes included. To move to newer versions, on the
Python version Render uses (3.12):

```powershell
python scripts\update_constraints.py
python -m venv .venv-check
.\.venv-check\Scripts\pip install -r requirements.txt pytest
.\.venv-check\Scripts\python -m pytest -q
```

Commit `constraints.txt` only if the tests pass. If a deploy does not go live (`/health` still shows the old
`commit`), Render kept the previous version running; `git revert` the change to `constraints.txt` and push.

## Rebuilding the dataset from official UK open data

`data/london_summary.parquet` is built by `scripts/build_from_official_uk_data.py` from these sources:

| Metric | Source | Publisher | Licence |
|---|---|---|---|
| Prices, transaction counts, tenure, property type | Price Paid Data 2019-2026 (category A, Greater London) | HM Land Registry | OGL v3.0 |
| Floor area (for £/m²), EPC efficiency, potential rating | Energy Performance of Buildings Data, domestic certificates | MHCLG | OGL v3.0 (non-address fields) |
| Coordinates, outward code, LSOA | ONS Postcode Directory (November 2026) | ONS | OGL v3.0, with OS / Royal Mail attribution |
| Deprivation (`imd`, rank, 1 = most deprived) | English Indices of Deprivation 2025, File 7 | MHCLG | OGL v3.0 |
| PM2.5 | Pollution Climate Mapping 2024 background annual mean, 1 km grid | DEFRA (UK-AIR) | OGL v3.0 |
| Crime, burglary (annualised per LSOA) | Street-level crime, latest 36 months | Metropolitan Police / City of London Police via data.police.uk | OGL v3.0 |
| PTAL | PTAL 2015, 100 m grid (latest bulk release) | TfL via London Datastore | OGL v2.0 |

Floor area is linked to each sale by matching the Land Registry SAON/PAON against EPC addresses
within the postcode (closest certificate lodged before the sale); unmatched sales fall back to the
postcode x property-type median floor area. Match rates are recorded in `build_info`.

For the Offer Pack the build also writes, for flats (F) and houses (D/S/T):
P25/P50/P75 £/m² over 2024-2026 per postcode and outward code (only from 3 or more sales); a
distance-weighted nearby benchmark per postcode, pooling up to 20 postcodes within 1.5 km that each
have at least 3 recent sales of the type, with weights 1 / (1 + (d / 250 m)²); and an evidence label
(strong: at least 30 sales within 800 m and (P75-P25)/P50 of 25% or less; moderate: at least 15 sales within
1.5 km; limited otherwise). With fewer than 5 pooled sales the benchmark falls back to outward-code quartiles.
`data/london_trend.parquet` holds the median £/m² per outward code (and London) x year x type.

```powershell
py -3.12 -m venv .venv-build
.\.venv-build\Scripts\pip install -r requirements-build.txt
# EPC bulk data needs a free GOV.UK One Login account: download the domestic certificates CSV from
# https://get-energy-performance-data.communities.gov.uk and put the zip/CSV files in data\raw_official\epc\
.\.venv-build\Scripts\python scripts\build_from_official_uk_data.py
.\.venv-build\Scripts\python scripts\generate_rankings.py
# re-run only the aggregates from the linked transactions cached by the last full build:
.\.venv-build\Scripts\python scripts\build_from_official_uk_data.py --no-download --from-cache
```

Every other source is downloaded automatically into `data/raw_official/`; reruns reuse existing files
(`--refresh` re-downloads). Build provenance (`build_info`: windows, row counts, linkage rates, sources,
licences) is embedded in the Parquet schema metadata and returned by `GET /health`.

## Licensing and attribution

This API's data is derived exclusively from official UK government open data, used under the
[Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/)
(TfL PTAL 2015 is published under the
[Open Government Licence v2.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/2/)).

- Contains HM Land Registry data © Crown copyright and database right 2026. This data is licensed under the Open Government Licence v3.0.
- Contains public sector information licensed under the Open Government Licence v3.0.
- Contains OS data © Crown copyright and database right 2026.
- Map boundaries: Office for National Statistics, Local Authority Districts (May 2026), licensed under the
  Open Government Licence v3.0. Contains OS data © Crown copyright and database right 2026.
- Contains Royal Mail data © Royal Mail copyright and database right 2026.
- Contains National Statistics data © Crown copyright and database right 2026.
- PTAL data © Transport for London, licensed under the Open Government Licence v2.0.
- EPC data: non-address fields are OGL v3.0; address fields carry Royal Mail / Ordnance Survey rights and
  are used only for record linkage. The API, web app and Offer Pack publish postcode-level and wider
  aggregates only.
- Responses are statistical indicators, not investment advice.


## Optional MCP server

Install the local MCP client dependencies separately from the Render API runtime:

```bash
pip install -r requirements-mcp.txt
```

