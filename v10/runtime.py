"""Set thread defaults before importing array libraries in the CLI and runners."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for key in (
    "OMP_THREAD_LIMIT",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
):
    os.environ[key] = "1"
