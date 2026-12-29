"""Where the training inputs and outputs live, whatever folder a command is started from."""

from __future__ import annotations

from pathlib import Path


def _project_root() -> Path:
    """The checkout this package runs from. An installed wheel has none, so there it is the current folder."""
    checkout = Path(__file__).resolve().parents[2]
    return checkout if (checkout / "configs" / "datasets.toml").is_file() else Path.cwd()


PROJECT_ROOT = _project_root()
CONFIGS = PROJECT_ROOT / "configs"
DATA = PROJECT_ROOT / "data"
RUNS = PROJECT_ROOT / "runs"
