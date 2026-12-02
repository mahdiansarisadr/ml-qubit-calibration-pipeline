"""When to recalibrate: fixed schedules vs a forecast-triggered tracker, on a drifting device.

Setup:
- Each device (seed) is calibrated once with the standard graph (spectroscopy -> Rabi -> Ramsey
  -> phase reference). It is then deep-copied, so every policy starts from the same state and sees
  the same 24 h of hidden drift (the drift tape gives common random numbers).
- q1 on every device has a TLS defect that switches its frequency by 40-120 kHz.
- Between calibrations the device "runs user jobs" (idles).

Policies (frequency only):
- `full_every_<T>`: the stage-1 Ramsey node with default settings (201 delays x 1000 shots, about
  40 s) every T.
- `grid5k_every_<T>`: a grid Ramsey tuned like the best 5k-shot setting in stage 3b (0.5 MHz
  detuning, 101 delays x 50 shots, maximum delay = T2*) every T.
- `adaptive_every_<T>`: the adaptive Bayesian Ramsey (prior std 50 kHz, target 1 kHz) every T.
- `tracker_<s>kHz`: the FrequencyTracker. It checks when the forecast std reaches s, learns the drift
  rate from its own history, and flags jumps.

Scores, per qubit over the 24 h, on the truth recorded every minute:
- RMS and 95th-percentile frequency error of the calibration state, and the fraction of time the
  error exceeds 5 kHz.
- Overhead: the fraction of device time spent calibrating.
- For the tracker: jump-detection precision and recall. A check is a true jump if the TLS state
  differs between the previous check and this one.

Outputs: results/stage3c_policies.csv (one row per device x qubit x policy),
results/stage3c_tracker_events.csv, docs/img/recalibration_policies.png and
docs/img/tracker_timeline.png.
"""

from __future__ import annotations

import argparse
import copy
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qcal.graph import CalibrationGraph
from qcal.ml.drift_tracker import FrequencyTracker, TrackerConfig
from qcal.nodes import adaptive_ramsey, ramsey
from qcal.sim import DriftingQPU
from qcal.state import CalibrationState

ROOT = Path(__file__).resolve().parents[1]
HOURS = 24.0
MIN = 60.0


def fixed_policy(kind: str, period: float):
    def calibrate(qpu, state, q):
        cal = state.qubit(q)
        if kind == "full":
            r = ramsey(qpu, state, q)  # stage-1 defaults
        elif kind == "grid5k":
            r = ramsey(qpu, state, q, detuning=0.0005, t_max=cal.t2_star, n_points=101, shots=50)
        else:
            r = adaptive_ramsey(qpu, state, q, prior_std=50e-6, target_std=1e-6, max_shots=20_000)
        if r.success:  # a fixed schedule keeps the old value if the fit fails
            state.update(q, r.node, {"f_q": r.updates["f_q"]})
        return r.success

    return calibrate, period


def simulate(qpu0: DriftingQPU, state0: CalibrationState, policy: str, horizon: float):
    """Run one policy on a copy of the device. Returns (per-qubit beliefs over time, calibration
    device time per qubit, number of checks, tracker events)."""
    qpu, state = copy.deepcopy(qpu0), copy.deepcopy(state0)
    qubits = list(qpu.qubits)
    t_start = qpu.clock
    beliefs = {q: [(qpu.clock, state.qubit(q).f_q)] for q in qubits}
    cal_time = dict.fromkeys(qubits, 0.0)
    n_checks = dict.fromkeys(qubits, 0)
    events = []

    if policy.startswith("rl_"):
        # rl_lam<lambda>_s<seed>: a PPO agent from stage 4c decides when the tracker checks
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        from qcal.ml.rl_scheduler import RecalibrationEnv, RLScheduledTracker

        path = ROOT / "results" / "stage4c_agents" / policy.replace("rl_", "ppo_")
        model = PPO.load(path)
        lam = float(policy.split("_")[1].removeprefix("lam"))
        vn = VecNormalize.load(
            str(path) + "_vecnormalize.pkl", DummyVecEnv([lambda: RecalibrationEnv(lam=lam)])
        )
        vn.training = False
        trackers = {q: RLScheduledTracker(FrequencyTracker(q, TrackerConfig()), model, vn) for q in qubits}
        for tr in trackers.values():
            tr.start(qpu.clock, 1e-6)
        next_t = {q: trackers[q].next_check() for q in qubits}
        run = lambda q: trackers[q].check(qpu, state)  # noqa: E731
    elif policy.startswith("tracker_"):
        sigma = float(policy.split("_")[1].removesuffix("kHz")) * 1e-6
        trackers = {q: FrequencyTracker(q, TrackerConfig(sigma_threshold=sigma)) for q in qubits}
        for tr in trackers.values():
            tr.start(qpu.clock, 1e-6)  # the full Ramsey left about 1 kHz uncertainty
        next_t = {q: trackers[q].next_check() for q in qubits}
        run = lambda q: trackers[q].check(qpu, state)  # noqa: E731
    else:
        kind, every = policy.split("_every_")
        period = float(every.removesuffix("min")) * MIN
        calibrate, _ = fixed_policy(kind, period)
        next_t = {q: t_start + period for q in qubits}
        run = lambda q: calibrate(qpu, state, q)  # noqa: E731

    end = t_start + horizon
    while True:
        q = min(next_t, key=next_t.get)
        if next_t[q] >= end:
            break
        if next_t[q] > qpu.clock:
            qpu.idle(next_t[q] - qpu.clock)
        t0 = qpu.clock
        out = run(q)
        cal_time[q] += qpu.clock - t0
        n_checks[q] += 1
        beliefs[q].append((qpu.clock, state.qubit(q).f_q))
        if policy.startswith(("tracker_", "rl_")):
            out = dict(out, tls=qpu.tls_on(q), policy=policy)
            events.append(out)
            next_t[q] = trackers[q].next_check()
        else:
            next_t[q] = qpu.clock + period
    if qpu.clock < end:
        qpu.idle(end - qpu.clock)
    return qpu, beliefs, cal_time, n_checks, events


def score(qpu, beliefs, cal_time, n_checks, t_start, horizon, policy, seed, traces=None):
    hist = pd.DataFrame(qpu.history)
    rows = []
    for q, b in beliefs.items():
        h = hist[(hist.qubit == q) & (hist.time_s >= t_start) & (hist.time_s <= t_start + horizon)]
        bt = np.array([x[0] for x in b])
        bf = np.array([x[1] for x in b])
        idx = np.searchsorted(bt, h.time_s.to_numpy(), side="right") - 1
        err = (bf[idx] - h.f_q.to_numpy()) * 1e6  # kHz
        if traces is not None:
            traces.append(
                pd.DataFrame(dict(seed=seed, qubit=q, policy=policy, time_s=h.time_s - t_start, err_khz=err))
            )
        rows.append(
            dict(
                seed=seed,
                qubit=q,
                policy=policy,
                rms_err_khz=float(np.sqrt(np.mean(err**2))),
                p95_abs_err_khz=float(np.percentile(np.abs(err), 95)),
                frac_time_err_gt_5khz=float(np.mean(np.abs(err) > 5)),
                overhead_pct=100 * cal_time[q] / horizon,
                checks=n_checks[q],
                tls_switches=int(np.abs(np.diff(h.tls.to_numpy())).sum()),
            )
        )
    return rows


POLICIES = [
    "full_every_60min",
    "full_every_240min",
    "grid5k_every_5min",
    "grid5k_every_30min",
    "adaptive_every_2min",
    "adaptive_every_10min",
    "adaptive_every_30min",
    "tracker_2kHz",
    "tracker_3kHz",
    "tracker_5kHz",
]


def run_device(args):
    seed, hours, policies = args
    qpu = DriftingQPU.random(2, seed=seed)
    state = CalibrationState()
    edges = [("qubit_spectroscopy", "rabi"), ("rabi", "ramsey"), ("ramsey", "ramsey_phase_reference")]
    CalibrationGraph(edges).run(qpu, state, list(qpu.qubits))
    t_start, horizon = qpu.clock, hours * 3600
    rows, events, timelines, traces = [], [], {}, []
    for policy in policies:
        t = time.time()
        q_end, beliefs, cal_time, n_checks, ev = simulate(qpu, state, policy, horizon)
        rows += score(q_end, beliefs, cal_time, n_checks, t_start, horizon, policy, seed, traces)
        for e in ev:
            events.append(dict(e, seed=seed))
        timelines[policy] = beliefs
        print(f"seed {seed} {policy}: {time.time() - t:.0f} s", flush=True)
    truth = pd.DataFrame(q_end.history)
    return rows, events, (seed, truth, timelines, t_start), pd.concat(traces)


def jump_scores(events: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (seed, qubit, policy), g in events.groupby(["seed", "qubit", "policy"]):
        tls = g.tls.astype(int).to_numpy()
        true_jump = np.r_[False, np.diff(tls) != 0]
        flagged = g.jump.to_numpy()
        tp = int((true_jump & flagged).sum())
        out.append(
            dict(
                seed=seed,
                qubit=qubit,
                policy=policy,
                true_jumps=int(true_jump.sum()),
                flagged=int(flagged.sum()),
                true_positives=tp,
            )
        )
    return pd.DataFrame(out)


def plot_tradeoff(df: pd.DataFrame, out: Path) -> None:
    agg = (
        df.groupby("policy").agg(rms=("rms_err_khz", "mean"), overhead=("overhead_pct", "mean")).reset_index()
    )
    fig, ax = plt.subplots(figsize=(7, 4.5))
    styles = {
        "full": ("s", "C0"),
        "grid5k": ("^", "C1"),
        "adaptive": ("o", "C2"),
        "tracker": ("*", "C3"),
        "rl": ("P", "C4"),
    }
    for _, r in agg.iterrows():
        kind = r.policy.split("_")[0]
        m, c = styles[kind]
        ax.scatter(r.overhead, r.rms, marker=m, color=c, s=90 if kind == "tracker" else 50)
        ax.annotate(
            r.policy.replace("_every_", " / "),
            (r.overhead, r.rms),
            fontsize=7,
            xytext=(4, 3),
            textcoords="offset points",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("calibration overhead (% of device time)")
    ax.set_ylabel("RMS frequency error over 24 h (kHz)")
    ax.set_title("Recalibration policies on a drifting device (mean over devices and qubits)", fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=120)


def plot_timeline(seed, truth, timelines, t_start, out: Path, qubit: str = "q1") -> None:
    h = truth[truth.qubit == qubit]
    hours = (h.time_s - t_start) / 3600
    f0 = h.f_q.iloc[0]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(hours, (h.f_q - f0) * 1e6, color="0.2", lw=1, label="true frequency")
    shown = [("full_every_240min", "C0"), ("adaptive_every_30min", "C2"), ("tracker_3kHz", "C3")]
    shown += [(p, "C4") for p in timelines if p.startswith("rl_")][:1]
    for policy, color in [(p, c) for p, c in shown if p in timelines]:
        b = timelines[policy][qubit]
        t = np.array([x[0] for x in b] + [t_start + HOURS * 3600])
        f = np.array([x[1] for x in b] + [b[-1][1]])
        ax.step((t - t_start) / 3600, (f - f0) * 1e6, where="post", color=color, lw=1.2, label=policy)
    ax.set_xlabel("time (hours)")
    ax.set_ylabel("frequency - start (kHz)")
    ax.set_title(f"Device seed {seed}, {qubit} (TLS defect): what each policy believes", fontsize=10)
    ax.legend(fontsize=7, ncol=4, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=120)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 11, 23])
    ap.add_argument("--hours", type=float, default=HOURS)
    ap.add_argument("--policies", nargs="+", default=POLICIES)
    ap.add_argument("--out-suffix", default="", help="suffix for result files (e.g. _rl)")
    ap.add_argument(
        "--traces-only",
        action="store_true",
        help="only save per-minute error traces (results/stage3c_error_traces.parquet), e.g. for stage 4b",
    )
    args = ap.parse_args()
    t0 = time.time()
    with Pool(2) as pool:
        out = pool.map(run_device, [(s, args.hours, args.policies) for s in args.seeds])
    (ROOT / "results").mkdir(exist_ok=True)
    pd.concat([o[3] for o in out]).to_parquet(
        ROOT / "results" / f"stage3c_error_traces{args.out_suffix}.parquet", index=False
    )
    if args.traces_only:
        print(f"saved traces in {time.time() - t0:.0f} s")
        return
    df = pd.DataFrame([r for o in out for r in o[0]])
    ev = pd.DataFrame([e for o in out for e in o[1]])
    (ROOT / "results").mkdir(exist_ok=True)
    df.to_csv(ROOT / "results" / f"stage3c_policies{args.out_suffix}.csv", index=False)
    ev.to_csv(ROOT / "results" / f"stage3c_tracker_events{args.out_suffix}.csv", index=False)
    js = jump_scores(ev)
    js.to_csv(ROOT / "results" / f"stage3c_jump_detection{args.out_suffix}.csv", index=False)
    plot_tradeoff(df, ROOT / "docs" / "img" / f"recalibration_policies{args.out_suffix}.png")
    seed, truth, timelines, t_start = out[0][2]
    plot_timeline(
        seed, truth, timelines, t_start, ROOT / "docs" / "img" / f"tracker_timeline{args.out_suffix}.png"
    )
    pd.set_option("display.width", 200)
    summary = df.groupby(["policy"]).agg(
        rms_err_khz=("rms_err_khz", "mean"),
        p95_abs_err_khz=("p95_abs_err_khz", "mean"),
        frac_time_err_gt_5khz=("frac_time_err_gt_5khz", "mean"),
        overhead_pct=("overhead_pct", "mean"),
        checks_per_day=("checks", "mean"),
    )
    summary.to_csv(ROOT / "results" / f"stage3c_summary{args.out_suffix}.csv")
    print(summary.sort_values("overhead_pct").to_string())
    print(js.groupby("policy")[["true_jumps", "flagged", "true_positives"]].sum().to_string())
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
