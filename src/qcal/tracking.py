"""Optional MLflow tracking. Logs params, per-qubit metrics and artifacts for each calibration run.

Enabled with `qcal run --mlflow` or `tracking: {mlflow: true}` in the config. The tracking server comes
from MLFLOW_TRACKING_URI (e.g. the docker-compose MLflow service); without it MLflow writes to ./mlruns.
Install with `pip install -e ".[tracking]"`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from qcal.nodes.base import NodeResult


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, f"{key}."))
        else:
            out[key] = v
    return out


def metrics_from_results(results: list[NodeResult]) -> dict[str, float]:
    m: dict[str, float] = {}
    for r in results:
        base = f"{r.qubit}.{r.node}"
        m[f"{base}.success"] = float(r.success)
        m[f"{base}.shots"] = float(r.shots_used)
        for k, v in r.fit.items():
            m[f"{base}.{k}"] = float(v)
    return m


def log_run(
    run_dir: Path, cfg: dict[str, Any], results: list[NodeResult], experiment: str = "qubit-calibration"
) -> str:
    """Log one calibration run to MLflow; returns the MLflow run id."""
    import mlflow  # optional dependency

    meta = json.loads((run_dir / "meta.json").read_text())
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=meta["run_id"]) as run:
        mlflow.set_tags(
            {k: str(meta[k]) for k in ("run_id", "git_commit", "config_hash", "qcal_version") if k in meta}
        )
        params = {k: v for k, v in _flatten(cfg).items() if not isinstance(v, list | tuple)}
        mlflow.log_params({k[:250]: str(v)[:500] for k, v in params.items()})
        metrics = metrics_from_results(results)
        metrics.update(
            {
                "runtime_s": meta["runtime_s"],
                "shots_total": meta["shots_total"],
                "success_rate": meta["n_success"] / max(1, meta["n_results"]),
            }
        )
        mlflow.log_metrics(metrics)
        for f in sorted(run_dir.glob("*")):
            if f.is_file():
                mlflow.log_artifact(str(f))
        return run.info.run_id
