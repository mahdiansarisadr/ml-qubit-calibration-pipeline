"""Benchmark: shots needed to re-calibrate a qubit frequency, adaptive Bayesian Ramsey vs grid sweeps.

Setting (frequency *re*-calibration):
- Each qubit was calibrated once with the standard graph (spectroscopy -> Rabi -> Ramsey).
- The frequency then moved by an unknown offset ~ N(0, 50 kHz), as after hours of drift or a TLS
  switch. The calibration state still holds the old frequency.
- Each method gets a total shot budget and returns a new frequency. We score
  |f_estimate - f_true|.

Methods:
- `adaptive`: the `adaptive_ramsey` node, run until its budget is spent (target_std = 0). Its
  pulse phase offset is measured once per qubit after the base calibration (`ramsey_phase_reference`,
  80k shots); that one-time cost is not counted per re-calibration.
- `adaptive_stop`: the same node with early stopping at a posterior std of 1 kHz (max 20k shots).
  It reports the shots it actually used.
- `grid`: the standard `ramsey` node (uniform delays, damped-cosine fit). For every budget we try
  32 settings (detuning x number of points x maximum delay, shots per point = budget / points).
  We report the setting with the lowest RMSE *on the same trials*. That choice favours the
  baseline, since in practice the best setting is unknown in advance. We also report the *median*
  setting's RMSE, to show how much the grid depends on tuning. If the node rejects its fit
  (R^2 < 0.8) but a fit exists, we still use the fitted frequency, which also favours the baseline.

Outputs: results/stage3b_adaptive_vs_grid.csv (one row per trial), a summary CSV and
docs/img/adaptive_vs_grid.png.
"""

from __future__ import annotations

import argparse
import itertools
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qcal.graph import CalibrationGraph
from qcal.nodes import adaptive_ramsey, ramsey
from qcal.sim import VirtualQPU
from qcal.state import CalibrationState

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = [500, 1000, 2000, 5000, 20_000]
GRID = {
    "detuning": [0.0002, 0.0005],  # GHz
    "n_points": [21, 51, 101, 201],
    "t_max": [4000.0, 10_000.0, 20_000.0, 40_000.0],  # ns
}
PRIOR_STD = 50e-6  # GHz


def base_calibration(qpu: VirtualQPU, qubits: list[str]) -> CalibrationState:
    state = CalibrationState()
    edges = [("qubit_spectroscopy", "rabi"), ("rabi", "ramsey"), ("ramsey", "ramsey_phase_reference")]
    CalibrationGraph(edges).run(qpu, state, qubits)
    return state


def run(args: tuple[int, int]) -> pd.DataFrame:
    seed, trials = args
    qpu = VirtualQPU.random(2, seed=seed)
    qubits = list(qpu.qubits)
    state = base_calibration(qpu, qubits)
    rng = np.random.default_rng(seed + 1000)
    rows = []
    for q in qubits:
        true_f = qpu.qubits[q].f_q
        offsets = rng.normal(0.0, PRIOR_STD, trials)
        for i, off in enumerate(offsets):
            state.qubit(q).f_q = true_f + off
            res = adaptive_ramsey(qpu, state, q, prior_std=PRIOR_STD, target_std=1e-6, max_shots=20_000)
            est = true_f + off + res.fit["delta_khz"] * 1e-6
            rows.append(
                dict(
                    seed=seed,
                    qubit=q,
                    trial=i,
                    offset_khz=off * 1e6,
                    budget=0,
                    method="adaptive_stop",
                    setting="target 1 kHz",
                    shots=res.shots_used,
                    err_khz=(est - true_f) * 1e6,
                    accepted=res.success,
                    posterior_std_khz=res.fit["posterior_std_khz"],
                )
            )
            for budget in BUDGETS:
                # adaptive
                state.qubit(q).f_q = true_f + off
                res = adaptive_ramsey(
                    qpu,
                    state,
                    q,
                    prior_std=PRIOR_STD,
                    target_std=0.0,
                    max_shots=budget,
                    contrast_shots=min(200, budget // 10),
                )
                est = true_f + off + res.fit["delta_khz"] * 1e-6
                rows.append(
                    dict(
                        seed=seed,
                        qubit=q,
                        trial=i,
                        offset_khz=off * 1e6,
                        budget=budget,
                        method="adaptive",
                        setting="",
                        shots=res.shots_used,
                        err_khz=(est - true_f) * 1e6,
                        accepted=res.success,
                        posterior_std_khz=res.fit["posterior_std_khz"],
                    )
                )
                # grid settings
                for det, n, t_max in itertools.product(*GRID.values()):
                    shots = budget // n
                    if shots < 5:
                        continue
                    state.qubit(q).f_q = true_f + off
                    r = ramsey(qpu, state, q, detuning=det, t_max=t_max, n_points=n, shots=shots)
                    if "fringe_freq" in r.fit:
                        est = true_f + off - det + r.fit["fringe_freq"]
                    else:
                        est = true_f + off  # no fit: frequency unchanged
                    rows.append(
                        dict(
                            seed=seed,
                            qubit=q,
                            trial=i,
                            offset_khz=off * 1e6,
                            budget=budget,
                            method="grid",
                            setting=f"det={det * 1e3:g}MHz,n={n},tmax={t_max / 1e3:g}us",
                            shots=shots * n,
                            err_khz=(est - true_f) * 1e6,
                            accepted=r.success,
                        )
                    )
    return pd.DataFrame(rows)


def rmse_ci(err: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap confidence interval of the RMSE (resampling trials)."""
    rng = np.random.default_rng(seed)
    e2 = np.asarray(err) ** 2
    boots = np.sqrt(e2[rng.integers(0, len(e2), (n_boot, len(e2)))].mean(axis=1))
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["method", "setting", "budget"])
    s = g.agg(
        rmse_khz=("err_khz", lambda e: float(np.sqrt(np.mean(e**2)))),
        median_abs_khz=("err_khz", lambda e: float(np.median(np.abs(e)))),
        within_2khz=("err_khz", lambda e: float(np.mean(np.abs(e) < 2))),
        mean_shots=("shots", "mean"),
        n=("err_khz", "size"),
    ).reset_index()
    grid = s[s.method == "grid"]
    best_grid = grid.sort_values("rmse_khz").groupby("budget").head(1).assign(method="grid_best")
    median_grid = (
        grid.groupby("budget")
        .agg(rmse_khz=("rmse_khz", "median"), within_2khz=("within_2khz", "median"), n=("n", "first"))
        .reset_index()
        .assign(method="grid_median_setting", setting="median over settings")
    )
    out = pd.concat([s[s.method.isin(["adaptive", "adaptive_stop"])], best_grid, median_grid])
    lo, hi = [], []
    for _, r in out.iterrows():
        if r.method == "grid_median_setting":
            lo.append(np.nan)
            hi.append(np.nan)
            continue
        m = "grid" if r.method == "grid_best" else r.method
        e = df[(df.method == m) & (df.setting == r.setting) & (df.budget == r.budget)].err_khz
        a, b = rmse_ci(e.to_numpy())
        lo.append(a)
        hi.append(b)
    out = out.assign(rmse_ci95_lo=lo, rmse_ci95_hi=hi)
    return out.sort_values(["budget", "method"])


def plot(summary: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for method, label in [
        ("grid_median_setting", "grid sweep, median setting"),
        ("grid_best", "grid sweep, best of 32 settings (chosen in hindsight)"),
        ("adaptive", "adaptive Bayesian Ramsey (no tuning)"),
    ]:
        s = summary[summary.method == method].sort_values("budget")
        yerr = None
        if s.rmse_ci95_lo.notna().all():
            yerr = [s.rmse_khz - s.rmse_ci95_lo, s.rmse_ci95_hi - s.rmse_khz]
        ax.errorbar(s.budget, s.rmse_khz, yerr=yerr, fmt="o-", capsize=3, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("shot budget per re-calibration")
    ax.set_ylabel("frequency error, RMSE (kHz)")
    ax.set_title("Re-calibrating a drifted qubit frequency (offset std 50 kHz)", fontsize=10)
    ax.text(
        0.02,
        0.03,
        "3 devices x 2 qubits x 12 offsets per point; bars: 95% bootstrap CI",
        transform=ax.transAxes,
        fontsize=7,
        color="0.4",
    )
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=120)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 11, 23])
    ap.add_argument("--trials", type=int, default=12, help="offsets per qubit per device")
    ap.add_argument("--summarise-only", action="store_true", help="rebuild summary and plot from the CSV")
    args = ap.parse_args()
    t0 = time.time()
    raw = ROOT / "results" / "stage3b_adaptive_vs_grid.csv"
    if args.summarise_only:
        df = pd.read_csv(raw, keep_default_na=False, na_values=[""])
        df["setting"] = df.setting.fillna("")
    else:
        with Pool(min(len(args.seeds), 2)) as pool:
            df = pd.concat(pool.map(run, [(s, args.trials) for s in args.seeds]), ignore_index=True)
        raw.parent.mkdir(exist_ok=True)
        df.to_csv(raw, index=False)
    summary = summarise(df)
    summary.to_csv(ROOT / "results" / "stage3b_summary.csv", index=False)
    plot(summary, ROOT / "docs" / "img" / "adaptive_vs_grid.png")
    pd.set_option("display.width", 200)
    print(summary.to_string(index=False))
    print(f"{len(df)} runs in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
