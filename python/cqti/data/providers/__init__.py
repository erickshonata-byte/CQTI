from .base import DataProvider, ProviderError, RawFetch


def get_provider(name: str) -> DataProvider:
    """Factory for configured providers. Add new providers here."""
    if name == "yfinance":
        from .yfinance_provider import YFinanceProvider
        return YFinanceProvider()
    raise ValueError(f"Unknown data provider: {name!r}")


__all__ = ["DataProvider", "ProviderError", "RawFetch", "get_provider"]
