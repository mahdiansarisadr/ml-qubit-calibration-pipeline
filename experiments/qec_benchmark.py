"""Code x decoder benchmark under phenomenological noise (see qcal.qec.circuits).

Codes: rotated surface codes d = 3, 5, 7, 9, 11 and bivariate bicycle codes [[72,12,6]], [[90,8,10]]
and [[144,12,12]] (Bravyi et al. 2024, Table 3).

Experiment: a Z-basis memory with d rounds (d = the code's distance) at data and measurement error
rate p. Decoders as in qcal.qec.decoders; matching only where a matching graph exists.

Sampling: for each (code, decoder, p), shots in batches until 100 logical failures, 200k shots or
`--seconds` of decoding time, whichever comes first. Everything is reported, including points with
few failures, with a 95% Wilson interval.

Reported rates:
- `p_fail`: probability that any logical qubit is flipped after the whole experiment.
- `ler_round_logical`: logical error rate per round per logical qubit,
  1 - (1 - p_fail)^(1 / (rounds * k)). This assumes failures are spread evenly over rounds and
  logical qubits; it is the usual way to compare codes with different k and d.

Outputs: results/stage4a_qec.csv (appended per point, so a partial run keeps its results),
docs/img/qec_codes.png and docs/img/qec_decoders.png.
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qcal.qec.circuits import memory_circuit
from qcal.qec.codes import get_code
from qcal.qec.decoders import DECODERS, Decoder, NotApplicable

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "stage4a_qec.csv"
CODES = ["surface_d3", "surface_d5", "surface_d7", "surface_d9", "surface_d11", "bb_72", "bb_90", "bb_144"]
PS = [0.001, 0.002, 0.003, 0.005, 0.007, 0.01, 0.015, 0.02, 0.03]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def per_round_logical(p_fail: float, rounds: int, k: int) -> float:
    return 1 - (1 - p_fail) ** (1 / (rounds * k))


def run_point(task) -> dict | None:
    code_name, decoder, p, seconds, seed = task
    code = get_code(code_name)
    rounds = code.d
    circ = memory_circuit(code.h_z, code.l_z, rounds, p, p)
    dem = circ.detector_error_model()
    try:
        dec = Decoder(decoder, dem)
    except NotApplicable:
        return None
    sampler = circ.compile_detector_sampler(seed=seed)
    shots = fails = 0
    t_dec = 0.0
    batch = 256
    while fails < 100 and shots < 200_000 and t_dec < seconds:
        det, obs = sampler.sample(batch, separate_observables=True)
        t = time.perf_counter()
        pred = dec.decode_batch(det)
        t_dec += time.perf_counter() - t
        fails += int((pred != obs).any(axis=1).sum())
        shots += batch
        batch = min(batch * 2, 8192)
    lo, hi = wilson(fails, shots)
    pf = fails / shots
    row = dict(
        code=code_name, family=code.family, n=code.n, k=code.k, d=code.d,
        qubits_per_logical=code.qubits_per_logical, decoder=decoder, p=p, rounds=rounds,
        shots=shots, failures=fails, p_fail=pf, p_fail_lo=lo, p_fail_hi=hi,
        ler_round_logical=per_round_logical(pf, rounds, code.k),
        ler_round_logical_lo=per_round_logical(lo, rounds, code.k),
        ler_round_logical_hi=per_round_logical(hi, rounds, code.k),
        us_per_shot=1e6 * t_dec / shots,
    )  # fmt: skip
    pd.DataFrame([row]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
    msg = f"{code_name:12s} {decoder:11s} p={p:<6} fails {fails:4d}/{shots:7d} "
    msg += f"LER/round/logical {row['ler_round_logical']:.2e}  {row['us_per_shot']:.0f} us/shot"
    print(msg, flush=True)
    return row


REFERENCE_DECODER = {"surface": "mwpm", "bivariate_bicycle": "bp_osd"}


def plot_codes(df: pd.DataFrame, out: Path) -> None:
    """One reference decoder per family (matching for surface, BP+OSD for BB codes), so every point
    of a curve has the same decoder. Points with no observed failure are drawn as open triangles
    at the 95% upper bound."""
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for i, (code, g) in enumerate(df.groupby("code", sort=False, observed=True)):
        c0 = g.iloc[0]
        g = g[g.decoder == REFERENCE_DECODER[c0.family]].sort_values("p")
        style = "--" if c0.family == "surface" else "-"
        dec = REFERENCE_DECODER[c0.family]
        label = f"{code} [[{c0.n},{c0.k},{c0.d}]] ({dec}), {c0.qubits_per_logical:.0f} qubits/logical"
        seen = g[g.failures > 0]
        ax.errorbar(seen.p, seen.ler_round_logical,
                    yerr=[seen.ler_round_logical - seen.ler_round_logical_lo,
                          seen.ler_round_logical_hi - seen.ler_round_logical],
                    fmt="o" + style, ms=4, capsize=2, label=label, color=f"C{i}")  # fmt: skip
        none = g[g.failures == 0]
        ax.scatter(none.p, none.ler_round_logical_hi, marker="v", facecolors="none", edgecolors=f"C{i}", s=30)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("physical error rate p (data and measurement)")
    ax.set_ylabel("logical error rate per round per logical qubit")
    ax.set_title("Surface vs bivariate-bicycle codes, phenomenological noise "
                 "(open triangles: no failures seen, 95% upper bound)", fontsize=8)  # fmt: skip
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(out, dpi=120)


def plot_decoders(df: pd.DataFrame, out: Path, p: float = 0.005) -> None:
    g = df[np.isclose(df.p, p)]
    codes = list(dict.fromkeys(g.code))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    width = 0.13
    for j, dec in enumerate(DECODERS):
        h = g[g.decoder == dec].set_index("code").reindex(codes)
        x = np.arange(len(codes)) + (j - 2.5) * width
        axes[0].bar(x, h.p_fail, width, label=dec)
        axes[1].bar(x, h.us_per_shot, width, label=dec)
    for ax in axes:
        ax.set_xticks(np.arange(len(codes)))
        ax.set_xticklabels(codes, rotation=30, fontsize=8)
        ax.set_yscale("log")
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylabel(f"logical failure probability (d rounds, p = {p})")
    axes[1].set_ylabel("decoding time per shot (us, 1 CPU core)")
    axes[0].legend(fontsize=7)
    fig.suptitle("Decoders compared (missing bar = not applicable or no failures observed)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=120)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", nargs="+", default=CODES)
    ap.add_argument("--ps", type=float, nargs="+", default=PS)
    ap.add_argument("--seconds", type=float, default=25.0)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    if not args.plot_only:
        OUT.parent.mkdir(exist_ok=True)
        if OUT.exists():
            OUT.unlink()
        tasks = [(c, dec, p, args.seconds, 1000 + i) for i, (c, dec, p) in
                 enumerate((c, dec, p) for c in args.codes for dec in DECODERS for p in args.ps)]  # fmt: skip
        # interleave expensive and cheap tasks so both workers stay busy
        tasks.sort(key=lambda t: (t[2], t[0]))
        with Pool(2) as pool:
            list(pool.imap_unordered(run_point, tasks))
    df = pd.read_csv(OUT)
    df["code"] = pd.Categorical(df.code, categories=[c for c in CODES if c in set(df.code)], ordered=True)
    df = df.sort_values(["code", "decoder", "p"])
    plot_codes(df, ROOT / "docs" / "img" / "qec_codes.png")
    plot_decoders(df, ROOT / "docs" / "img" / "qec_decoders.png")


if __name__ == "__main__":
    main()
