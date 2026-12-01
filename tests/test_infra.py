import json

import pandas as pd
import pytest
import yaml

from qcal.cli import run
from qcal.store import config_hash, load_history

FAST_CFG = {
    "device": {"n_qubits": 1, "seed": 11},
    "nodes": {
        "randomized_benchmarking": {"lengths": [1, 50, 200], "n_sequences": 6, "shots": 300},
        "ramsey": {"n_points": 101},
        "drag": {"n_points": 11},
    },
}


@pytest.fixture
def cfg_file(tmp_path):
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(FAST_CFG))
    return p


def test_run_writes_complete_run_folder(cfg_file, tmp_path):
    out = run(str(cfg_file), runs_dir=str(tmp_path / "runs"), use_mlflow=False)
    for name in ["meta.json", "config.yaml", "results.parquet", "state.json", "truth.json"]:
        assert (out / name).exists(), name
    meta = json.loads((out / "meta.json").read_text())
    assert meta["config_hash"] == config_hash(FAST_CFG)
    assert meta["shots_total"] > 0 and meta["runtime_s"] > 0
    df = pd.read_parquet(out / "results.parquet")
    assert set(df["node"]) >= {"qubit_spectroscopy", "rabi", "ramsey", "drag", "randomized_benchmarking"}
    assert "update.f_q" in df.columns and "fit.error_per_gate" in df.columns
    assert (out / "raw" / "q0_rabi.parquet").exists()


def test_history_concatenates_runs(cfg_file, tmp_path):
    runs = tmp_path / "runs"
    run(str(cfg_file), runs_dir=str(runs), use_mlflow=False)
    run(str(cfg_file), runs_dir=str(runs), use_mlflow=False)
    hist = load_history(runs)
    assert hist["run_id"].nunique() == 2
    assert hist["timestamp"].is_monotonic_increasing


def test_mlflow_logging(cfg_file, tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    run(str(cfg_file), runs_dir=str(tmp_path / "runs"), use_mlflow=True)
    mlflow.set_tracking_uri(uri)
    runs = mlflow.search_runs(experiment_names=["qubit-calibration"])
    assert len(runs) == 1
    row = runs.iloc[0]
    assert row["metrics.q0.rabi.amp_pi"] > 0
    assert row["metrics.success_rate"] == pytest.approx(1.0)
    assert row["tags.config_hash"] == config_hash(FAST_CFG)
