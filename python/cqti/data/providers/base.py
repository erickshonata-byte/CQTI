"""Provider interface. New data sources implement DataProvider; the pipeline is provider-agnostic."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import pandas as pd


class ProviderError(RuntimeError):
    """Raised when a provider cannot return usable data (never answered with made-up data)."""


@dataclass
class RawFetch:
    """Exactly what the provider returned, plus the request that produced it."""
    provider: str
    symbol: str
    interval: str
    request: dict[str, Any]
    frame: pd.DataFrame
    retrieved_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))


class DataProvider(ABC):
    """Abstract historical OHLCV provider."""

    name: str = "abstract"
    #: Human-readable licensing / usage note recorded in every raw manifest.
    license_note: str = ""
    #: Known limitations recorded in manifests and docs/DATA_PROVIDERS.md.
    limitations: tuple[str, ...] = ()

    @abstractmethod
    def fetch_ohlcv(self, symbol: str, start: str, end: str | None,
                    interval: str = "1d") -> RawFetch:
        """Fetch raw bars. Must raise ProviderError on failure or empty results."""

    @abstractmethod
    def normalize(self, raw: RawFetch, asset_class: str) -> pd.DataFrame:
        """Convert a RawFetch to the canonical schema (cqti.data.schema) without filling gaps."""
