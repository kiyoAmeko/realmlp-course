"""Fixed experimental design and traceable configuration."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path.cwd()
CONFIG = ROOT / "configs/study.json"


def read(path: Path) -> Any:
    """Load a UTF-8 JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, obj: Any) -> None:
    """Write JSON atomically. Reject invalid numeric values."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".writing")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def sha(path: Path) -> str:
    """Compute the file digest for provenance."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class Run:
    """One prespecified fit, reusable by several comparisons."""

    phase: str
    data: str
    model: str
    split: int
    seed: int
    pct: int = 100
    eps: float = 0.1

    @property
    def name(self) -> str:
        """Encode split, seed, subset and smoothing in the ID."""
        suffix = (
            f"_e{round(100 * self.eps):02d}" if self.model == "real" else ""
        )
        return (
            f"{self.phase}_{self.data}_{self.model}_s{self.split:02d}"
            f"_r{self.seed}_p{self.pct:03d}{suffix}"
        )


def design(cfg: dict) -> list[Run]:
    """Enumerate E0, the main study, two extensions and a diagnostic."""
    runs = []
    seeds = cfg["train_seeds"]
    for data in cfg["data"]:
        for model in cfg["models"]:
            runs.append(Run("E0", data, model, 99, 811, 25))
            for i, seed in enumerate(seeds):
                phase = "E2" if model == "real" else "E1"
                runs.append(Run(phase, data, model, i, seed))
                if i < cfg["analysis_splits"]:
                    runs.extend(
                        Run("E5", data, model, i, seed, p)
                        for p in cfg["fractions"]
                    )
                    if model == "real":
                        runs.extend(
                            Run("E3", data, model, i, seed, eps=e)
                            for e in cfg["epsilon"]
                        )
    for model in ["real", "mlp"]:
        runs.extend(Run("D1", "car", model, 0, j) for j in seeds[1:3])
    if len({r.name for r in runs}) != len(runs):
        raise ValueError("Duplicate experiment IDs")
    return runs
