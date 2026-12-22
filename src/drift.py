"""Population Stability Index (PSI) drift monitoring.

PSI compares a feature's distribution in a reference period against a
current period over reference-quantile bins:

    PSI = sum( (actual% - expected%) * ln(actual% / expected%) )

Conventional reading: < 0.10 stable, 0.10-0.25 moderate shift,
> 0.25 significant shift (retraining trigger).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-4  # proportion floor so empty bins stay finite


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # near-constant reference: fall back to value shares
        values = np.unique(reference)
        expected = np.array([(reference == v).mean() for v in values])
        actual = np.array([(current == v).mean() for v in values])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        expected = np.histogram(reference, bins=edges)[0] / len(reference)
        actual = np.histogram(current, bins=edges)[0] / len(current)
    expected = np.clip(expected, EPS, None)
    actual = np.clip(actual, EPS, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def psi_level(value: float) -> str:
    if value < 0.10:
        return "stable"
    if value < 0.25:
        return "moderate"
    return "significant"


def psi_report(reference: pd.DataFrame, current: pd.DataFrame,
               columns: list[str]) -> pd.DataFrame:
    rows = [
        {"feature": c, "psi": psi(reference[c].values, current[c].values)}
        for c in columns
    ]
    out = pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
    out["level"] = out["psi"].map(psi_level)
    return out
