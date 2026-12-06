"""Seeding and run-directory / episode-logging helpers shared by all scripts."""

from __future__ import annotations

import csv
import json
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and torch global RNGs. Components should still use their own seeded generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=Path(__file__).parent
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True, cwd=Path(__file__).parent
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def make_run_dir(root: str | Path, name: str, config: dict[str, Any], extra: dict[str, Any] | None = None) -> Path:
    """Create ``root/<name>_<timestamp>/`` holding a config snapshot and run metadata."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = Path(root) / f"{name}_{stamp}"
    suffix = 1
    while run_dir.exists():
        run_dir = Path(root) / f"{name}_{stamp}_{suffix}"
        suffix += 1
    run_dir.mkdir(parents=True)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    meta = {"name": name, "created": stamp, "git_commit": git_commit(), **(extra or {})}
    with open(run_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    return run_dir


class EpisodeLogger:
    """Append one CSV row per episode. Columns are fixed by the first row written."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._file = open(self.path, "w", newline="")
        self._writer: csv.DictWriter | None = None

    def log(self, row: dict[str, Any]) -> None:
        if self._writer is None:
            self._writer = csv.DictWriter(self._file, fieldnames=list(row))
            self._writer.writeheader()
        elif set(row) != set(self._writer.fieldnames):
            raise ValueError(f"Row keys {sorted(row)} differ from header {sorted(self._writer.fieldnames)}")
        self._writer.writerow(row)
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
