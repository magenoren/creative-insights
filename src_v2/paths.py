"""Paths for the analysis. The same code runs on either simulated year:
    UA_VERSION=v2 (default)  naive playbook   -> data_v2/, outputs_v2/
    UA_VERSION=v3            rational playbook -> data_v3/, outputs_v3/
Set it in PowerShell with:  $env:UA_VERSION = "v3"   (run_v3.ps1 does this)."""
import os
from pathlib import Path

VERSION = os.getenv("UA_VERSION", "v2")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / f"data_{VERSION}"              # the simulated year (inputs)
OUT = ROOT / f"outputs_{VERSION}"            # analysis outputs
TRUTH = ROOT / f"ground_truth_{VERSION}"     # evaluation only, never used by src_v2/
GENERATOR = ROOT / f"generator_{VERSION}"    # evaluation only (planted rules)
