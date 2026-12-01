"""Command-line entry point: `qcal run --config configs/default.yaml`."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import yaml

from qcal.graph import CalibrationGraph
from qcal.plots import plot_results
from qcal.sim import VirtualQPU
from qcal.state import CalibrationState


def run(config_path: str, out_dir: str | None = None) -> Path:
    cfg = yaml.safe_load(Path(config_path).read_text())
    dev = cfg.get("device", {})
    qpu = VirtualQPU.random(n_qubits=dev.get("n_qubits", 2), seed=dev.get("seed", 0))
    qubits = list(qpu.qubits)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(out_dir or Path("runs") / stamp)
    out.mkdir(parents=True, exist_ok=True)

    state = CalibrationState()
    results = CalibrationGraph().run(qpu, state, qubits, params=cfg.get("nodes", {}))

    state.save(out / "state.json")
    (out / "results.json").write_text(json.dumps([r.to_dict() for r in results], indent=2))
    # Ground truth is saved separately so evaluation can score the calibration; nodes never see it.
    truth = {q: vars(p) for q, p in qpu.qubits.items()}
    (out / "truth.json").write_text(json.dumps(truth, indent=2))
    plot_results(results, out)

    for r in results:
        print(f"[{'OK' if r.success else 'FAIL':4s}] {r.qubit} {r.node:20s} {r.message}")
    print(f"outputs in {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(prog="qcal")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the calibration graph on a virtual QPU")
    r.add_argument("--config", default="configs/default.yaml")
    r.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.config, args.out)


if __name__ == "__main__":
    main()
