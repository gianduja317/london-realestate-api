"""MCP tools for the London Real Estate & ESG Risk Scoring API.

Run with: python mcp_server.py
"""
from __future__ import annotations

import os
from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP

API_BASE = "https://london-realestate-api.onrender.com"
SAMPLE_URL = f"{API_BASE}/api/v1/london/sample"
SCORE_URL = f"{API_BASE}/api/v1/london/score"
RENT_CHECK_URL = f"{API_BASE}/api/v1/rent-check"
mcp = FastMCP("London Real Estate API")


def _json_or_error(response: httpx.Response) -> dict[str, Any]:
    try:
        data = response.json()
    except ValueError:
        data = {"detail": response.text[:2000]}
    return data if isinstance(data, dict) else {"data": data}


@mcp.tool()
async def get_london_property_sample() -> dict[str, Any]:
    """Get the free live property and ESG sample for E20 1EJ; no wallet needed."""
    async with httpx.AsyncClient(timeout=90.0) as client:
        response = await client.get(SAMPLE_URL)
    return _json_or_error(response)


@mcp.tool()
async def score_london_postcode(postcode: str) -> dict[str, Any]:
    """Score a London postcode; successful paid requests cost $0.05 USDC on Base."""
    private_key = os.getenv("EVM_PRIVATE_KEY", "").strip()
    if not private_key:
        async with httpx.AsyncClient(timeout=90.0) as client:
            response = await client.get(SCORE_URL, params={"postcode": postcode})
        if response.status_code == 402:
            return {
                "error": "payment_required",
                "message": "This postcode score costs $0.05 USDC on Base Mainnet. Set EVM_PRIVATE_KEY to a funded Base wallet (with Base USDC), then restart the MCP server. To try the service without a wallet, call get_london_property_sample() first.",
                "payment_network": "eip155:8453",
                "price": "0.05 USDC",
                "sample_tool": "get_london_property_sample",
            }
        return _json_or_error(response)

    try:
        from eth_account import Account
        from x402 import x402Client
        from x402.http.clients import x402HttpxClient
        from x402.mechanisms.evm import EthAccountSigner
        from x402.mechanisms.evm.exact.register import register_exact_evm_client

        account = Account.from_key(private_key)
        payment_client = x402Client()
        register_exact_evm_client(payment_client, EthAccountSigner(account))
        async with x402HttpxClient(payment_client, timeout=90.0) as client:
            response = await client.get(SCORE_URL, params={"postcode": postcode})
        return _json_or_error(response)
    except Exception as exc:
        return {
            "error": "payment_client_error",
            "message": f"Could not complete the x402 payment request: {type(exc).__name__}: {exc}",
            "hint": "Check that EVM_PRIVATE_KEY is valid and the wallet has enough USDC on Base Mainnet.",
        }


@mcp.tool()
async def check_london_rent(postcode: str, rent: float, bedroom_type: str, rent_period: str = "pcm") -> dict[str, Any]:
    """Compare a London rent with ONS recorded rents for the outward code (median and quartile range), or the
    ONS borough average when the local sample is too small; $0.05 USDC on Base when x402 is on.

    bedroom_type: room, studio, 1, 2, 3 or 4plus. rent_period: pcm (per month) or pw (per week).
    """
    body = {"postcode": postcode, "rent": rent, "bedroom_type": bedroom_type, "rent_period": rent_period}
    private_key = os.getenv("EVM_PRIVATE_KEY", "").strip()
    if not private_key:
        async with httpx.AsyncClient(timeout=90.0) as client:
            response = await client.post(RENT_CHECK_URL, json=body)
        if response.status_code == 402:
            return {
                "error": "payment_required",
                "message": "This rent check costs $0.05 USDC on Base Mainnet. Set EVM_PRIVATE_KEY to a funded Base wallet (with Base USDC), then restart the MCP server. The same check is free for people in the web app at /app.",
                "payment_network": "eip155:8453",
                "price": "0.05 USDC",
            }
        return _json_or_error(response)

    try:
        from eth_account import Account
        from x402 import x402Client
        from x402.http.clients import x402HttpxClient
        from x402.mechanisms.evm import EthAccountSigner
        from x402.mechanisms.evm.exact.register import register_exact_evm_client

        payment_client = x402Client()
        register_exact_evm_client(payment_client, EthAccountSigner(Account.from_key(private_key)))
        async with x402HttpxClient(payment_client, timeout=90.0) as client:
            response = await client.post(RENT_CHECK_URL, json=body)
        return _json_or_error(response)
    except Exception as exc:
        return {
            "error": "payment_client_error",
            "message": f"Could not complete the x402 payment request: {type(exc).__name__}: {exc}",
            "hint": "Check that EVM_PRIVATE_KEY is valid and the wallet has enough USDC on Base Mainnet.",
        }


if __name__ == "__main__":
    mcp.run(transport="stdio")
