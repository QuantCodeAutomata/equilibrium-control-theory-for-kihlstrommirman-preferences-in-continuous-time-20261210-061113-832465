"""Helpers for saving aggregate result tables and comparing values with the paper.

Public signatures
-----------------
verdict(value, paper, rel_tol=0.10, material=0.50) -> str
compare_table(rows: dict[str, tuple[float, float]]) -> pandas.DataFrame   # name -> (replicated, paper)
save_table(df, filename) -> Path          # writes into results/
results_path(filename) -> Path
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def results_path(filename: str) -> Path:
    """Path of a file directly inside results/ (no subdirectories)."""
    RESULTS_DIR.mkdir(exist_ok=True)
    return RESULTS_DIR / filename


def save_table(df: pd.DataFrame, filename: str) -> Path:
    """Write an aggregate table (rows are not dates or bars) as csv in results/."""
    path = results_path(filename)
    df.to_csv(path, index=False)
    return path


def verdict(value: float, paper: float, rel_tol: float = 0.10, material: float = 0.50) -> str:
    """'reproduced' within rel_tol of the paper value with the same sign, 'not reproduced' beyond `material`
    relative difference or with the opposite sign, else 'partially reproduced'."""
    if paper == 0:
        return "reproduced" if abs(value) <= 1e-12 else "not reproduced"
    if np.sign(value) != np.sign(paper):
        return "not reproduced"
    rel = abs(value - paper) / abs(paper)
    if rel <= rel_tol:
        return "reproduced"
    return "not reproduced" if rel > material else "partially reproduced"


def compare_table(rows: list[dict]) -> pd.DataFrame:
    """Rows with keys label, replicated, paper -> table with relative difference and verdict."""
    df = pd.DataFrame(rows)
    df["rel_diff"] = (df["replicated"] - df["paper"]) / df["paper"]
    df["verdict"] = [verdict(v, p) for v, p in zip(df["replicated"], df["paper"])]
    return df
