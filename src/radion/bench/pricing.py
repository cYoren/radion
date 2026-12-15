"""The price table for cost per task. Read-only, from ``pricing.yaml``."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

PRICING_FILE = Path(__file__).with_name("pricing.yaml")


@dataclass(frozen=True)
class Price:
    usd_per_mtok_in: float
    usd_per_mtok_out: float
    source: str
    checked: str


@lru_cache(maxsize=1)
def _table(path: str = str(PRICING_FILE)) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def is_local(subject: str) -> bool:
    """A subject that runs here with no provider: its cost is zero."""
    base = subject.split("@", 1)[0]
    return base in (_table().get("local") or [])


def price_of(model: str | None, *, table: dict | None = None) -> Price | None:
    """The listed price of ``provider/model``, or None when it is not priced."""
    if not model:
        return None
    entry = ((table or _table()).get("models") or {}).get(model)
    if not entry:
        return None
    return Price(
        usd_per_mtok_in=float(entry["usd_per_mtok_in"]),
        usd_per_mtok_out=float(entry["usd_per_mtok_out"]),
        source=str(entry["source"]),
        checked=str(entry["checked"]),
    )


def usd(
    subject: str,
    model: str | None,
    tokens_in: int,
    tokens_out: int,
    *,
    table: dict | None = None,
) -> float | None:
    """Dollars for one run: 0.0 for a local subject, None when the model is unpriced."""
    if is_local(subject):
        return 0.0
    price = price_of(model, table=table)
    if price is None:
        return None
    return round(
        tokens_in / 1e6 * price.usd_per_mtok_in + tokens_out / 1e6 * price.usd_per_mtok_out, 6
    )


__all__ = ["Price", "is_local", "price_of", "usd"]
