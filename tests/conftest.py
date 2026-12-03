"""Shared test configuration.

The app reads its configuration from environment variables at import time, so every test module must
see the same values: they are set here, before any test module imports main.
x402 is enabled against the public Base Sepolia facilitator (queried once at start-up), so the tests
need network access.
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RAPIDAPI_SECRET = "test-rapidapi-secret"
os.environ.update({
    "ENABLE_X402": "true",
    "X402_NETWORK": "base-sepolia",
    "X402_PAY_TO": "0x000000000000000000000000000000000000dEaD",
    "X402_FACILITATOR_URL": "https://x402.org/facilitator",
    "RAPIDAPI_PROXY_SECRET": RAPIDAPI_SECRET,
    "PAYWALL_ENABLED": "false",
    "WEB_RATE_LIMIT_PER_MIN": "20",
})
for k in ("CDP_API_KEY_ID", "CDP_API_KEY_SECRET", "STRIPE_CHECKOUT_URL", "CHECKOUT_URL", "PAYMENT_PROVIDER"):
    os.environ.pop(k, None)


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    import main

    with TestClient(main.app) as c:
        yield c


@pytest.fixture(autouse=True)
def _reset_rate_limit():
    import web

    web.limiter.reset()
    yield
