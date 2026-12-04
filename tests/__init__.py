"""Test package: put repo root and python/ on sys.path (no editable install needed)."""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for p in (_ROOT, _ROOT / "python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
