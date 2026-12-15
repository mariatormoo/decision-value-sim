"""Accuracy vs. decision value: a minimal Monte Carlo experiment.

Question: if model B has lower forecast error than model A, how many hold/act
decisions change, and where does the decision value come from?

Setup (all quantities in % of annual excess return):
  alpha = true edge of an opportunity           alpha ~ N(mu, sd_alpha)
  f_A   = alpha + e_A                           e_A ~ N(0, sd_a)
  f_B   = alpha + e_B                           e_B ~ N(0, sd_b), corr(e_A, e_B) = rho
  rule  : act if the decision score exceeds `threshold`, otherwise hold
  value : acting is worth (alpha - threshold); holding is worth 0

Decision score:
  shrink=False -> the raw forecast f
  shrink=True  -> the Bayesian posterior mean E[alpha | f] under the N(mu, sd_alpha) prior

Deliberate simplifications: binary decisions, normal errors, risk-neutral linear
value, no portfolio effects, no retraining. The threshold stands in for costs,
constraints and mandate limits.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, fields

import numpy as np


@dataclass(frozen=True)
class Params:
    n: int = 2_000_000
    mu: float = 2.0
    sd_alpha: float = 3.0
    sd_a: float = 3.0
    sd_b: float = 2.5
    rho: float = 0.96        # correlation between the two models' forecast errors
    threshold: float = 2.0
    seed: int = 42
    shrink: bool = False

    def validate(self) -> None:
        if self.n <= 0:
            raise ValueError("n must be positive")
        if min(self.sd_alpha, self.sd_a, self.sd_b) <= 0:
            raise ValueError("standard deviations must be positive")
        if not -1.0 <= self.rho <= 1.0:
            raise ValueError("rho must be in [-1, 1]")


def _share(part: float, total: float) -> float:
    return float(part / total) if total != 0 else 0.0


ZONES = ((0.0, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, np.inf))
EDGES = np.arange(-10.0, 10.5, 0.5)


def simulate(p: Params = Params()) -> dict:
    """Run one experiment and return summary statistics."""
    p.validate()
    rng = np.random.default_rng(p.seed)
    alpha = rng.normal(p.mu, p.sd_alpha, p.n)
    z_a = rng.normal(0.0, 1.0, p.n)
    z_noise = rng.normal(0.0, 1.0, p.n)
    e_a = p.sd_a * z_a
    e_b = p.sd_b * (p.rho * z_a + np.sqrt(1.0 - p.rho ** 2) * z_noise)
    f_a, f_b = alpha + e_a, alpha + e_b

    if p.shrink:
        w_a = p.sd_alpha ** 2 / (p.sd_alpha ** 2 + p.sd_a ** 2)
        w_b = p.sd_alpha ** 2 / (p.sd_alpha ** 2 + p.sd_b ** 2)
        s_a = p.mu + w_a * (f_a - p.mu)
        s_b = p.mu + w_b * (f_b - p.mu)
    else:
        s_a, s_b = f_a, f_b

    act_a, act_b = s_a > p.threshold, s_b > p.threshold
    value_a = np.where(act_a, alpha - p.threshold, 0.0)
    value_b = np.where(act_b, alpha - p.threshold, 0.0)
    oracle = np.where(alpha > p.threshold, alpha - p.threshold, 0.0)
    diff = value_b - value_a

    err_a, err_b = s_a - alpha, s_b - alpha          # error of the decision score
    rmse_a = float(np.sqrt(np.mean(err_a ** 2)))
    rmse_b = float(np.sqrt(np.mean(err_b ** 2)))
    sq_red = err_a ** 2 - err_b ** 2
    signed = s_a - p.threshold                       # distance of the old score to the boundary
    dist = np.abs(signed)

    zones = []
    for lo, hi in ZONES:
        m = (dist >= lo) & (dist < hi)
        zones.append({
            "zone": f"[{lo:g}, {hi:g})",
            "share_of_cases": float(m.mean()),
            "share_of_value_gain": _share(diff[m].sum(), diff.sum()),
            "share_of_sq_error_reduction": _share(sq_red[m].sum(), sq_red.sum()),
            "share_decisions_changed": float((act_a != act_b)[m].mean()),
        })

    # signed profile in 0.5-pt bins (cases beyond +/-10 pts fall outside the bins)
    h_err, _ = np.histogram(signed, bins=EDGES, weights=sq_red)
    h_val, _ = np.histogram(signed, bins=EDGES, weights=diff)

    return {
        "rmse_a": rmse_a,
        "rmse_b": rmse_b,
        "rmse_improvement": 1.0 - rmse_b / rmse_a,
        "error_correlation": float(np.corrcoef(err_a, err_b)[0, 1]),
        "decisions_changed": float((act_a != act_b).mean()),
        "value_a": float(value_a.mean()),
        "value_b": float(value_b.mean()),
        "value_oracle": float(oracle.mean()),
        "value_gain": float(diff.mean()),
        "value_gain_se": float(diff.std() / np.sqrt(p.n)),
        "value_gain_relative": _share(diff.mean(), value_a.mean()),
        "zones": zones,
        "profile": {
            "edges": EDGES.tolist(),
            "sq_error_reduction_share": (h_err / sq_red.sum()).tolist() if sq_red.sum() else [0.0] * len(h_err),
            "value_gain_share": (h_val / diff.sum()).tolist() if diff.sum() else [0.0] * len(h_val),
        },
    }


def plot_profile(res: dict, path: str, p: Params = Params()) -> None:
    """One-panel chart: where the accuracy gain is vs. where the decision value is."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pr = res["profile"]
    edges = np.array(pr["edges"])
    mid = (edges[:-1] + edges[1:]) / 2
    err = 100 * np.array(pr["sq_error_reduction_share"])
    val = 100 * np.array(pr["value_gain_share"])
    near = 100 * res["zones"][0]["share_of_value_gain"]
    cases = 100 * res["zones"][0]["share_of_cases"]
    far = 100 * res["zones"][3]["share_of_sq_error_reduction"]

    fig, ax = plt.subplots(figsize=(7, 6.2), dpi=200)
    ax.bar(mid, err, width=0.5, color="#C5CCD6", label="Share of total squared-error reduction")
    ax.bar(mid, val, width=0.5, color="#1F3A5F", label="Share of total decision-value gain")
    ax.axvline(0, color="#B03A2E", lw=1.6, ls="--")
    ymax = max(30.0, float(np.ceil(val.max() / 5) * 5 + 6))
    ax.set_ylim(0, ymax)
    ax.text(0, ymax - 0.5, "hold  |  act\nthreshold", color="#B03A2E", ha="center", va="top",
            fontsize=9, fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_xlim(-10, 10)
    ax.set_xlabel("Old model's decision score minus threshold (percentage points)", fontsize=10)
    ax.set_ylabel("Share of total improvement (%), per 0.5-pt bin", fontsize=10)
    ax.set_title(f"A {100 * res['rmse_improvement']:.0f}% reduction in forecast RMSE changed only "
                 f"{100 * res['decisions_changed']:.1f}% of decisions", loc="left", fontsize=12, fontweight="bold")
    ax.text(0.99, 0.62, f"{cases:.0f}% of cases → {near:.0f}% of\ndecision-value gain\n(within 1 pt of the threshold)",
            transform=ax.transAxes, ha="right", fontsize=10, color="#1F3A5F", fontweight="bold")
    ax.text(0.99, 0.40, f"{far:.0f}% of error reduction →\nno decision changes\n(beyond 4 pts from the threshold)",
            transform=ax.transAxes, ha="right", fontsize=10, color="#5F6B7A", fontweight="bold")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="center right", bbox_to_anchor=(1.0, 0.86))
    fig.text(0.01, 0.01, f"Synthetic simulation · {p.n / 1e6:g}M opportunities · Decision threshold: "
             f"{p.threshold:g}% · Forecast error SD: {p.sd_a:.1f}% → {p.sd_b:.1f}% · "
             f"Error correlation: {p.rho:g}", fontsize=7, color="#555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def print_report(res: dict, p: Params) -> None:
    print(f"RMSE A {res['rmse_a']:.3f} | B {res['rmse_b']:.3f} | improvement {100 * res['rmse_improvement']:.1f}%")
    print(f"Effective error correlation: {res['error_correlation']:.3f}")
    print(f"Decisions changed: {100 * res['decisions_changed']:.1f}%")
    print(f"Net value  A {res['value_a']:.3f} | B {res['value_b']:.3f} | oracle {res['value_oracle']:.3f}")
    print(f"Value gain {res['value_gain']:+.4f} (SE {res['value_gain_se']:.4f}), "
          f"{100 * res['value_gain_relative']:+.1f}% vs A")
    print(f"\n{'|score_A - threshold|':<22}{'cases':>8}{'value gain':>12}{'sq.err red.':>13}{'changed':>9}")
    for z in res["zones"]:
        print(f"{z['zone']:<22}{100 * z['share_of_cases']:>7.1f}%{100 * z['share_of_value_gain']:>11.1f}%"
              f"{100 * z['share_of_sq_error_reduction']:>12.1f}%{100 * z['share_decisions_changed']:>8.1f}%")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for f in fields(Params):
        if f.type in ("bool", bool):
            ap.add_argument(f"--{f.name.replace('_', '-')}", action="store_true", default=f.default)
        else:
            ap.add_argument(f"--{f.name.replace('_', '-')}", type=type(f.default), default=f.default)
    ap.add_argument("--plot", default=None, help="save the chart to this path")
    args = vars(ap.parse_args())
    plot_path = args.pop("plot")
    p = Params(**args)
    res = simulate(p)
    print_report(res, p)
    if plot_path:
        plot_profile(res, plot_path, p)
        print(f"\nChart saved to {plot_path}")


if __name__ == "__main__":
    main()
