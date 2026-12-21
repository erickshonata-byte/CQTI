"""Small HTML formatting helpers shared by the dashboard and the report."""
from __future__ import annotations

import html
import math
from typing import Any


def esc(x: Any) -> str:
    return html.escape(str(x))


def num(x: Any, kind: str = "") -> str:
    """Format a number; missing values are shown as 'n/a'."""
    if x is None or isinstance(x, str) or not math.isfinite(float(x)):
        return esc(x) if isinstance(x, str) else "n/a"
    s = f"{x:.1%}" if kind == "%" else f"{x:,.2f}"
    return (s if s.strip("-0.,%") else s.lstrip("-")).replace("-", "−")      # no "−0.0%"
