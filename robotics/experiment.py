"""Locations and conditions shared by the bundled seed-0 experiment."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENT = "PandaPickAndPlace-v3"
CONDITIONS = ("baseline", "domain_randomized", "federated")
CHECKPOINTS = {name: ROOT / "models" / name / "policy.zip" for name in CONDITIONS}
