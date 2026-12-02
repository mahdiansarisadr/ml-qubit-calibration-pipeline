"""From calibration quality to logical error rate.

How the noise is built:
- A miscalibrated qubit frequency (estimate minus truth = delta) makes the qubit's frame rotate by
  2 pi delta T per syndrome round of length T. Pauli twirling turns that rotation into a Z error
  with probability sin^2(pi delta T).
- Each data qubit's Z-error probability per round is therefore
  p_i = p0 + sin^2(pi delta_i T), with p0 = 0.003 for everything else, T = 1 us, and measurement
  error p0. (A first run used p0 = 0.001, but at that level the codes suppress errors so well that
  80k shots per cell saw almost no failures.)
- The deltas come from stage 3c: per-minute frequency errors of each calibration policy over 24 h,
  on 3 devices x 2 qubits (results/stage3c_error_traces.parquet).

A "device snapshot" gives every data qubit of the code a delta drawn at random from the policy's
pooled per-minute errors. Qubits are assumed to drift independently, and half the traces are
TLS qubits.

For each policy and code we draw `--snapshots` snapshots and sample `--shots` X-basis memory shots
(Z errors, d rounds) from each. We then decode with three noise models given to the decoder:
- `true`: the decoder knows every p_i (oracle).
- `average`: the decoder knows only the policy's average p (uniform).
- `naive`: the decoder assumes p0 everywhere, i.e. it ignores miscalibration.

Decoders: matching for surface codes, BP+OSD for bivariate bicycle codes. To keep the run
affordable, all three noise models are compared on surface d = 5 and BB [[72,12,6]]; surface d = 7
and BB [[144,12,12]] are decoded with the true noise only. Logical error rate per round per
logical qubit is computed from pooled failures, as in stage 4a, with 95% Wilson intervals.

Caveats:
- Coherent errors are approximated as stochastic (Pauli twirling).
- T = 1 us is assumed.
- Qubits are independent.
- Noise is phenomenological.

Outputs: results/stage4b_calibration_qec.csv and docs/img/calibration_to_qec.png.
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from qec_benchmark import wilson  # noqa: E402  (same folder)

from qcal.qec.circuits import dem_matrices, memory_circuit
from qcal.qec.codes import get_code
from qcal.qec.decoders import Decoder

ROOT = Path(__file__).resolve().parents[1]
P0 = 3e-3
T_ROUND = 1e-6  # s
CODES = {"surface_d5": "mwpm", "surface_d7": "mwpm", "bb_72": "bp_osd", "bb_144": "bp_osd"}
ALL_VARIANTS = {"surface_d5", "bb_72"}
POLICIES = [
    "perfect",
    "full_every_60min",
    "grid5k_every_5min",
    "adaptive_every_10min",
    "tracker_5kHz",
    "tracker_3kHz",
]


def dephasing(delta_khz: np.ndarray) -> np.ndarray:
    return np.sin(np.pi * delta_khz * 1e3 * T_ROUND) ** 2


def run(task) -> list[dict]:
    code_name, policy, errs, snapshots, shots, seed = task
    code = get_code(code_name)
    rng = np.random.default_rng(seed)
    rounds = code.d
    naive_dem = memory_circuit(code.h_x, code.l_x, rounds, P0, P0).detector_error_model()
    _, _, naive_priors = dem_matrices(naive_dem)
    p_avg = P0 + float(np.mean(dephasing(errs)))
    avg_dem = memory_circuit(code.h_x, code.l_x, rounds, p_avg, P0).detector_error_model()
    _, _, avg_priors = dem_matrices(avg_dem)
    variants = ("true", "average", "naive") if code_name in ALL_VARIANTS else ("true",)
    fails = dict.fromkeys(variants, 0)
    n_total = 0
    t0 = time.time()
    for s in range(snapshots):
        delta = rng.choice(errs, size=code.n)
        p_data = P0 + dephasing(delta)
        circ = memory_circuit(code.h_x, code.l_x, rounds, p_data, P0)
        dem = circ.detector_error_model()
        det, obs = circ.compile_detector_sampler(seed=seed * 1000 + s).sample(
            shots, separate_observables=True
        )
        for variant, pri in (("true", None), ("average", avg_priors), ("naive", naive_priors)):
            if variant not in fails:
                continue
            pred = Decoder(CODES[code_name], dem, priors=pri).decode_batch(det)
            fails[variant] += int((pred != obs).any(axis=1).sum())
        n_total += shots
    rows = []
    for variant, f in fails.items():
        pf = f / n_total
        rows.append(
            dict(
                code=code_name,
                k=code.k,
                d=code.d,
                policy=policy,
                decoder_noise_model=variant,
                decoder=CODES[code_name],
                shots=n_total,
                failures=f,
                p_fail=pf,
                mean_p_data=p_avg,
                ler_round_logical=1 - (1 - pf) ** (1 / (rounds * code.k)),
            )  # fmt: skip
        )
    print(
        f"{code_name} {policy}: {fails} / {n_total}, mean p {p_avg:.2e} ({time.time() - t0:.0f} s)",
        flush=True,
    )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshots", type=int, default=50)
    ap.add_argument("--shots", type=int, default=4000)
    ap.add_argument("--plot-only", action="store_true", help="recompute intervals and plot from the CSV")
    args = ap.parse_args()
    csv = ROOT / "results" / "stage4b_calibration_qec.csv"
    if args.plot_only:
        df = add_intervals(pd.read_csv(csv))
        df.to_csv(csv, index=False)
        plot(df, ROOT / "docs" / "img" / "calibration_to_qec.png")
        return
    tr = pd.read_parquet(ROOT / "results" / "stage3c_error_traces.parquet")
    tasks = []
    for i, policy in enumerate(POLICIES):
        errs = np.zeros(1) if policy == "perfect" else tr[tr.policy == policy].err_khz.to_numpy()
        for j, code in enumerate(CODES):
            tasks.append((code, policy, errs, args.snapshots, args.shots, 10 * i + j + 1))
    with Pool(2) as pool:
        rows = [r for rs in pool.map(run, tasks) for r in rs]
    df = add_intervals(pd.DataFrame(rows))
    df.to_csv(csv, index=False)
    plot(df, ROOT / "docs" / "img" / "calibration_to_qec.png")
    print(df.pivot_table(index="policy", columns=["code", "decoder_noise_model"], values="ler_round_logical"))


def add_intervals(df: pd.DataFrame) -> pd.DataFrame:
    """95% Wilson intervals, converted to per-round per-logical-qubit rates."""
    lo, hi = zip(*(wilson(int(f), int(n)) for f, n in zip(df.failures, df.shots, strict=True)), strict=True)
    scale = 1 / (df.d * df.k)  # rounds = d
    return df.assign(
        ler_lo=1 - (1 - np.array(lo)) ** scale,
        ler_hi=1 - (1 - np.array(hi)) ** scale,
    )


def plot(df: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.4, 1]})
    pols = [p for p in POLICIES if p in set(df.policy)]
    labels = [p.replace("_every_", " / ") for p in pols]

    # left: policy -> logical error rate, decoder given the true noise
    ax = axes[0]
    g = df[df.decoder_noise_model == "true"]
    width = 0.2
    for j, code in enumerate(CODES):
        h = g[g.code == code].set_index("policy").reindex(pols)
        x = np.arange(len(pols)) + (j - 1.5) * width
        seen = h.failures > 0
        y = h.ler_round_logical
        ax.bar(x[seen], y[seen], width, color=f"C{j}", label=code,
               yerr=[(y - h.ler_lo)[seen], (h.ler_hi - y)[seen]], capsize=2)  # fmt: skip
        ax.scatter(x[~seen], h.ler_hi[~seen], marker="v", color=f"C{j}", s=25, zorder=3)
    ax.set_xticks(np.arange(len(pols)))
    ax.set_xticklabels(labels, rotation=20, fontsize=8)
    ax.set_yscale("log")
    ax.set_ylabel("logical error per round per logical qubit")
    ax.set_title("Calibration policy -> logical error (decoder knows the true noise;\n"
                 "triangles: no failures seen, 95% upper bound)", fontsize=9)  # fmt: skip
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # right: what the decoder is told about the noise
    ax = axes[1]
    variants = ["true", "average", "naive"]
    k = 0
    for code in sorted(ALL_VARIANTS):
        for v, hatch in zip(variants, ["", "//", ".."], strict=True):
            h = df[(df.code == code) & (df.decoder_noise_model == v)].set_index("policy").reindex(pols)
            x = np.arange(len(pols)) + (k - 2.5) * 0.13
            ax.bar(x, h.failures, 0.13, color="C0" if code.startswith("surface") else "C2", hatch=hatch,
                   edgecolor="white", label=f"{code}, decoder noise model: {v}")  # fmt: skip
            k += 1
    ax.set_xticks(np.arange(len(pols)))
    ax.set_xticklabels(labels, rotation=20, fontsize=8)
    ax.set_ylabel("logical failures in 200k shots")
    ax.set_title("What the decoder is told about the noise", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(out, dpi=120)


if __name__ == "__main__":
    main()
