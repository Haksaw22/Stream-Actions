"""Small shared utilities: seeding, device, logging, metrics."""
from __future__ import annotations

import csv
import os
import random
from typing import Dict, Iterable, List

import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device(pref: str = "auto") -> str:
    if pref != "auto":
        return pref
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def crafter_score(success_rates_pct: Iterable[float]) -> float:
    """Official Crafter Score (Hafner 2021): geometric mean of (1 + s_i),
    where s_i is the per-achievement success rate in percent (0..100).

        S = exp( mean_i ln(1 + s_i) ) - 1

    Returns a value in [0, 100].
    """
    rates = np.asarray(list(success_rates_pct), dtype=np.float64)
    rates = np.clip(rates, 0.0, 100.0)
    return float(np.exp(np.mean(np.log(1.0 + rates))) - 1.0)


def entropy(probs: np.ndarray, eps: float = 1e-12) -> float:
    p = np.asarray(probs, dtype=np.float64)
    p = p / max(p.sum(), eps)
    return float(-np.sum(p * np.log(p + eps)))


class CSVLogger:
    """Append-only CSV logger that writes a header on first row."""

    def __init__(self, path: str):
        self.path = path
        ensure_dir(os.path.dirname(path))
        self._fields: List[str] | None = None

    def log(self, row: Dict) -> None:
        write_header = self._fields is None and not os.path.exists(self.path)
        if self._fields is None:
            self._fields = list(row.keys())
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self._fields)
            if write_header:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in self._fields})
