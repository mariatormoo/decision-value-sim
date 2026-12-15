"""Robustness: many seeds and a one-at-a-time sensitivity table.

    python experiments.py            # writes results/seeds.md and results/sensitivity.md
"""
from __future__ import annotations

import argparse
import os
from dataclasses import replace

import numpy as np

from simulate import Params, simulate

SCENARIOS = [
    ("Base case", {}),
    ("Error correlation 0.90", {"rho": 0.90}),
    ("Error correlation 0.80", {"rho": 0.80}),
    ("Error correlation 0.60", {"rho": 0.60}),
    ("Bigger improvement (sd_b = 2.0)", {"sd_b": 2.0}),
    ("Smaller improvement (sd_b = 2.8)", {"sd_b": 2.8}),
    ("Threshold 0%", {"threshold": 0.0}),
    ("Threshold 4%", {"threshold": 4.0}),
    ("Noisier models (sd 4.0 -> 3.3)", {"sd_a": 4.0, "sd_b": 3.3}),
    ("Bayesian shrinkage, threshold 2% (= prior mean)*", {"shrink": True}),
    ("Bayesian shrinkage, threshold 4%*", {"shrink": True, "threshold": 4.0}),
]


def row(res: dict) -> list[float]:
    return [
        100 * res["rmse_improvement"],
        100 * res["decisions_changed"],
        100 * res["value_gain_relative"],
        100 * res["zones"][0]["share_of_cases"],
        100 * res["zones"][0]["share_of_value_gain"],
        100 * res["zones"][3]["share_of_sq_error_reduction"],
    ]


def sensitivity(base: Params) -> str:
    head = ("| Scenario | RMSE reduction | Decisions changed | Value gain vs A | Cases within 1 pt | "
            "Value gain within 1 pt | Error reduction beyond 4 pts |\n|---|---|---|---|---|---|---|\n")
    out = head
    for name, kw in SCENARIOS:
        r = row(simulate(replace(base, **kw)))
        out += f"| {name} | " + " | ".join(f"{v:.1f}%" for v in r) + " |\n"
    return out


def seeds(base: Params, k: int) -> str:
    rows = np.array([row(simulate(replace(base, seed=s))) for s in range(k)])
    names = ["RMSE reduction", "Decisions changed", "Value gain vs A", "Cases within 1 pt",
             "Value gain within 1 pt", "Error reduction beyond 4 pts"]
    out = f"| Metric (base case, {k} seeds) | Mean | SD across seeds | Min | Max |\n|---|---|---|---|---|\n"
    for i, n in enumerate(names):
        c = rows[:, i]
        out += f"| {n} | {c.mean():.2f}% | {c.std(ddof=1):.3f} | {c.min():.2f}% | {c.max():.2f}% |\n"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    base = Params(n=a.n)
    os.makedirs(a.out, exist_ok=True)
    s1, s2 = seeds(base, a.seeds), sensitivity(base)
    open(os.path.join(a.out, "seeds.md"), "w").write(s1)
    open(os.path.join(a.out, "sensitivity.md"), "w").write(s2)
    print(s1, "\n", s2)


if __name__ == "__main__":
    main()
