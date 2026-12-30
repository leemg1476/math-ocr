"""Only the frozen optical modules are required by the regional reader."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "v10"))

# isort: split
import runtime  # noqa: E402,F401
