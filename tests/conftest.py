"""Top-level pytest configuration."""
from __future__ import annotations

import sys
from pathlib import Path

# Make tests/ importable for fixture modules across multiple test files.
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
