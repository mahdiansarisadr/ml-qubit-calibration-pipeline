"""Command-line entry point.

qcal run --config configs/default.yaml [--runs-dir runs] [--mlflow]
qcal history --runs-dir runs
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from qcal.graph import CalibrationGraph
from qcal.plots import plot_results
from qcal.sim import VirtualQPU
from qcal.state import CalibrationState
from qcal.store import RunStore, load_history, new_run_id


def run(config_path: str, runs_dir: str = "runs", use_mlflow: bool | None = None) -> Path:
    cfg = yaml.safe_load(Path(config_path).read_text())
    dev = cfg.get("device", {})
    qpu = VirtualQPU.random(n_qubits=dev.get("n_qubits", 2), seed=dev.get("seed", 0))
    qubits = list(qpu.qubits)

    run_id = new_run_id(cfg)
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    t0 = time.perf_counter()
    state = CalibrationState()
    results = CalibrationGraph().run(qpu, state, qubits, params=cfg.get("nodes", {}))
    runtime = time.perf_counter() - t0

    # Ground truth is saved separately so evaluation can score the calibration; nodes never see it.
    truth = {q: vars(p) for q, p in qpu.qubits.items()}
    out = RunStore(Path(runs_dir)).write(
        run_id, cfg, results, state.model_dump_json(indent=2), truth, runtime, started_at
    )
    plot_results(results, out)

    for r in results:
        print(f"[{'OK' if r.success else 'FAIL':4s}] {r.qubit} {r.node:24s} {r.message}")
    print(f"run {run_id}: {runtime:.1f} s, outputs in {out}")

    if use_mlflow is None:
        use_mlflow = bool(cfg.get("tracking", {}).get("mlflow", False))
    if use_mlflow:
        from qcal.tracking import log_run

        mlflow_id = log_run(out, cfg, results)
        print(f"logged to MLflow run {mlflow_id}")
    return out


def history(runs_dir: str = "runs") -> None:
    df = load_history(runs_dir)
    if df.empty:
        print(f"no runs under {runs_dir}")
        return
    cols = [c for c in ["run_id", "qubit", "node", "success", "message"] if c in df]
    print(df[cols].to_string(index=False, max_colwidth=60))


def main() -> None:
    ap = argparse.ArgumentParser(prog="qcal")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the calibration graph on a virtual QPU")
    r.add_argument("--config", default="configs/default.yaml")
    r.add_argument("--runs-dir", default="runs")
    r.add_argument("--mlflow", action="store_true", default=None, help="log the run to MLflow")
    h = sub.add_parser("history", help="list node results across stored runs")
    h.add_argument("--runs-dir", default="runs")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.config, args.runs_dir, args.mlflow)
    elif args.cmd == "history":
        history(args.runs_dir)


if __name__ == "__main__":
    main()
