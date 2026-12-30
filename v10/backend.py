"""Confine registration of the legacy optical modules to one import."""

import sys

from runtime import ROOT

if str(ROOT / "v8") not in sys.path:
    sys.path.insert(0, str(ROOT / "v8"))
