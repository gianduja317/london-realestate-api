"""
payments.py
Provider-neutral checkout / verification layer for paid web products (the London Offer Pack).

Access is decided in one place, ``access_for(product, token)``:

  PAYWALL_ENABLED=false (default)  -> "free_beta": the product is generated for everyone.
  PAYWALL_ENABLED=true, no provider -> "locked": HTTP 402, nothing can unlock it yet.
  PAYWALL_ENABLED=true + provider   -> "paid" when provider.verify(token, product) is True,
                                       otherwise "locked" (402 with the provider's checkout link).

No payment provider ships in this repository on purpose. To add one (e.g. Stripe or Lemon Squeezy),
implement the ``PaymentProvider`` protocol in its own module, call ``register_provider("stripe",
factory)`` at import time, and set PAYMENT_PROVIDER=stripe. ``verify`` must check the token with the
provider's API or a signed webhook record (never trust the client), and must be idempotent.

Environment
  PAYWALL_ENABLED     true/false (default false)
  PAYMENT_PROVIDER    registered provider name (default: none)
  CHECKOUT_URL        optional static checkout link shown while locked, and only when a provider
                      is registered (STRIPE_CHECKOUT_URL is still read as a legacy alias)
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Protocol

OFFER_PACK = "offer_pack"
PRODUCTS = {OFFER_PACK: {"name": "London Offer Pack", "price_label": "£7.99"}}


class PaymentProvider(Protocol):
    name: str

    def create_checkout(self, product: str, metadata: Dict[str, str]) -> str:
        """Return a checkout URL for ``product``; metadata is echoed back by the provider."""

    def verify(self, token: str, product: str) -> bool:
        """True only if ``token`` proves a completed, unrefunded purchase of ``product``."""


_REGISTRY: Dict[str, Callable[[], PaymentProvider]] = {}


def register_provider(name: str, factory: Callable[[], PaymentProvider]) -> None:
    _REGISTRY[name.strip().lower()] = factory


def _flag(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


def paywall_enabled() -> bool:
    return _flag("PAYWALL_ENABLED")


def provider_name() -> Optional[str]:
    name = os.getenv("PAYMENT_PROVIDER", "").strip().lower()
    return name if name and name != "none" else None


def get_provider() -> Optional[PaymentProvider]:
    name = provider_name()
    factory = _REGISTRY.get(name) if name else None
    return factory() if factory else None


def static_checkout_url() -> str:
    """Optional static checkout link, exposed ONLY while a real provider is registered.

    Without a provider nothing can verify a purchase, so showing a pay link would take money for a
    product that can never be unlocked.
    """
    if get_provider() is None:
        return ""
    return (os.getenv("CHECKOUT_URL") or os.getenv("STRIPE_CHECKOUT_URL") or "").strip()


@dataclass(frozen=True)
class Access:
    granted: bool
    mode: str                      # "free_beta" | "paid" | "locked"
    reason: str = ""
    checkout_url: Optional[str] = None


def access_for(product: str, token: Optional[str]) -> Access:
    if product not in PRODUCTS:
        raise KeyError(product)
    if not paywall_enabled():
        return Access(True, "free_beta")
    provider = get_provider()
    if provider is None:
        return Access(False, "locked", "Payments are not available yet.", None)
    if token and provider.verify(token, product):
        return Access(True, "paid")
    return Access(False, "locked", "Payment required.", static_checkout_url() or None)


def public_config(product: str = OFFER_PACK) -> Dict[str, object]:
    """What the browser may know: no secrets, no provider internals."""
    p = PRODUCTS[product]
    return {
        "product": p["name"],
        "price_label": p["price_label"],
        "paywall": paywall_enabled(),
        "payments_available": paywall_enabled() and get_provider() is not None,
        "checkout_url": static_checkout_url() or None,
    }
