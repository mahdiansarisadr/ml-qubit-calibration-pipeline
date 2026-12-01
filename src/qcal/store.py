"""Run store: every calibration run becomes a self-describing folder of Parquet + JSON files.

runs/<run_id>/
    meta.json            run id, UTC time, git commit, config hash, package version, runtime
    config.yaml          the exact config used
    results.parquet      one row per (qubit, node): success, shots, fit metrics, parameter updates
    raw/<qubit>_<node>.parquet   the raw sweep data behind each fit
    state.json           calibration state after the run
    truth.json           simulator ground truth (for evaluation only; nodes never see it)
    *.png                diagnostic plots

`load_history(root)` concatenates results.parquet across runs, which is what the drift and anomaly
models in stage 3 train on.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from qcal import __version__
from qcal.nodes.base import NodeResult


def git_commit(cwd: Path | None = None) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=cwd, capture_output=True, text=True
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def config_hash(cfg: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def new_run_id(cfg: dict[str, Any]) -> str:
    return f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}-{config_hash(cfg)[:6]}"


def results_frame(results: list[NodeResult], run_id: str, timestamp: str) -> pd.DataFrame:
    rows = []
    for r in results:
        row: dict[str, Any] = {
            "run_id": run_id,
            "timestamp": timestamp,
            "qubit": r.qubit,
            "node": r.node,
            "success": r.success,
            "shots_used": r.shots_used,
            "message": r.message,
        }
        row.update({f"fit.{k}": float(v) for k, v in r.fit.items()})
        row.update({f"update.{k}": float(v) for k, v in r.updates.items()})
        rows.append(row)
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


@dataclass
class RunStore:
    root: Path

    def write(
        self,
        run_id: str,
        cfg: dict[str, Any],
        results: list[NodeResult],
        state_json: str,
        truth: dict[str, Any],
        runtime_s: float,
        started_at: str,
    ) -> Path:
        out = Path(self.root) / run_id
        (out / "raw").mkdir(parents=True, exist_ok=True)
        meta = {
            "run_id": run_id,
            "started_at": started_at,
            "git_commit": git_commit(Path(__file__).parent),
            "config_hash": config_hash(cfg),
            "qcal_version": __version__,
            "runtime_s": round(runtime_s, 2),
            "n_results": len(results),
            "n_success": sum(r.success for r in results),
            "shots_total": sum(r.shots_used for r in results),
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
        (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        results_frame(results, run_id, started_at).to_parquet(out / "results.parquet", index=False)
        for r in results:
            cols = {
                k: v for k, v in r.data.items() if isinstance(v, list) and v and not isinstance(v[0], list)
            }
            if cols and len({len(v) for v in cols.values()}) == 1:
                pd.DataFrame(cols).to_parquet(out / "raw" / f"{r.qubit}_{r.node}.parquet", index=False)
        (out / "state.json").write_text(state_json)
        (out / "truth.json").write_text(json.dumps(truth, indent=2))
        return out


def load_history(root: str | Path) -> pd.DataFrame:
    """All node results across runs under `root`, oldest first."""
    files = sorted(Path(root).glob("*/results.parquet"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).sort_values("timestamp")
