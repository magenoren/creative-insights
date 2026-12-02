"""Central place for project paths, so no module hard-codes them."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MANUAL_DIR = ROOT / "data" / "manual"        # analyst decisions, e.g. name overrides
CONTEXT_DIR = ROOT / "context"           # team-written context: game profile, calendar events
AGENT_DIR = PROCESSED_DIR / "agent"      # agent outputs
TRUTH_DIR = ROOT / "ground_truth"  # evaluation only, never used by src/
