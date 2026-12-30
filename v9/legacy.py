"""Bridge to v8, which uses top-level sibling imports. No external engine is loaded."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V8 = ROOT / "v8"
if str(V8) not in sys.path:
    sys.path.insert(0, str(V8))
