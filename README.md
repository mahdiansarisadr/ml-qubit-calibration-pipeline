# ml-qubit-calibration-pipeline

Automated calibration of superconducting qubits on a **simulated quantum processor**, built the way a
production calibration stack is built: a dependency graph of calibration experiments, a versioned
calibration state, tests and CI. Planned next: ML for faster calibration and drift handling, and MLOps
infrastructure around it.

> Status: **stage 2 complete**. Six calibration nodes with fitted plots and randomized benchmarking,
> running standalone or inside QUAlibrate; Parquet run store, MLflow tracking, Docker, tests and CI.
> Next: stage 3, ML for faster calibration and drift.

## Why

Superconducting qubits must be re-tuned constantly: their frequencies, pulse amplitudes and coherence
drift over hours. Calibration is done as a graph of experiments (Kelly et al., *Physical qubit
calibration on a directed acyclic graph*, arXiv:1803.03226), and open frameworks such as Quantum
Machines' [QUAlibrate](https://github.com/qua-platform/qualibrate) organise it the same way. This repo
reproduces that workflow end to end on a physics simulator, so the ML and infrastructure layers can be
developed and benchmarked without hardware.

## Calibration graph

```
qubit_spectroscopy -> rabi -> ramsey -> drag -> randomized_benchmarking
                       \-> readout_discrimination
```

| Node | What it does |
|---|---|
| `qubit_spectroscopy` | Coarse high-power sweep, then fine low-power sweep; Lorentzian fit → qubit frequency. |
| `rabi` | Amplitude sweep of a 20 ns Gaussian pulse; cosine fit → π-pulse amplitude. |
| `ramsey` | π/2 – delay – π/2 with a deliberate 2 MHz detuning; damped-cosine fit → refined frequency and T2*. |
| `drag` | X90–Y180 vs Y90–X180 swept over the DRAG coefficient β; the crossing of the two line fits cancels phase errors from the third transmon level. |
| `readout_discrimination` | Single-shot IQ points for \|0⟩ and \|1⟩; linear discriminant analysis (train/test split) → threshold and assignment matrix. |
| `randomized_benchmarking` | Random Clifford sequences + inverse; fit A·pᵐ + B → error per Clifford and per gate. A check node: pass/fail against a threshold. |

Supporting pieces:
- **`qcal.sim.VirtualQPU`:** 3-level transmons simulated with [QuTiP](https://qutip.org) (Lindblad master equation, exact piecewise-constant propagators). It includes Gaussian/DRAG pulses with X/Y phases, T1/T2, readout assignment error, single-shot IQ readout with T1 decay during readout, and shot noise. True parameters are hidden from calibration code.
- **`qcal.graph.CalibrationGraph`:** runs nodes in dependency order per qubit; a failed node skips its descendants.
- **`qcal.state.CalibrationState`:** calibrated parameters with timestamps and a full update history (JSON).

### Results

Randomly generated 2-qubit device (`configs/default.yaml`, seed 7), compared with the simulator's
hidden true values:

| Qubit | Frequency error | π-amplitude error | T2* (fit) vs T2 (true) | Readout fidelity | DRAG β |
|---|---|---|---|---|---|
| q0 | 0.6 kHz | +0.3% | 36.2 vs 39.2 µs | 0.980 | 0.585 |
| q1 | 0.2 kHz | −0.03% | 43.1 vs 42.3 µs | 0.987 | 0.581 |

**DRAG matters.** Randomized benchmarking, error per physical gate (mean ± sd over 3 RB seeds):

| Qubit | β = 0 | β calibrated | Coherence limit ≈ t_g/3·(1/T1 + 1/T2) |
|---|---|---|---|
| q0 | 1.10e-3 ± 0.07e-3 | 2.7e-4 ± 1.1e-4 | 2.8e-4 |
| q1 | 7.4e-4 ± 1.5e-4 | 3.3e-4 ± 0.5e-4 | 2.9e-4 |

<p>
<img src="docs/img/q0_qubit_spectroscopy.png" width="32%">
<img src="docs/img/q0_rabi.png" width="32%">
<img src="docs/img/q0_ramsey.png" width="32%">
<img src="docs/img/q0_drag.png" width="32%">
<img src="docs/img/q0_readout_discrimination.png" width="32%">
<img src="docs/img/q0_randomized_benchmarking.png" width="32%">
</p>

## Quick start

```bash
pip install -e ".[dev,tracking,qualibrate]"   # the qualibrate extra installs on Python 3.12+ only
qcal run --config configs/default.yaml      # one calibration run -> runs/<run_id>/
qcal run --config configs/default.yaml --mlflow   # ... and log it to MLflow (./mlruns or $MLFLOW_TRACKING_URI)
qcal history                                # node results across all stored runs
pytest                                      # 23 tests
```

With Docker (MLflow server + calibration runner):

```bash
docker compose up -d mlflow                 # MLflow UI on http://localhost:5000
docker compose run --rm calibrate           # runs the graph, writes ./runs, logs to MLflow
```

## Running in QUAlibrate

The same nodes run inside Quantum Machines' [QUAlibrate](https://github.com/qua-platform/qualibrate)
(v2.0, Python 3.12+: on 3.11 QUAlibrate 2.0 pins an older numpy than this repo needs). Each calibration is a QUAlibrate node script in [`qualibrate_nodes/`](qualibrate_nodes), and
`qcal_full_calibration.py` composes them into a QUAlibrate graph with the same dependencies.

- **Parameters.** Each node's NodeParameters class is generated from the qcal node's keyword
  arguments, so every sweep setting can be edited in the QUAlibrate UI.
- **Outcomes.** Nodes report outcomes per qubit, so QUAlibrate drops a failed qubit from downstream
  nodes.
- **State.** Calibration state persists between nodes in a JSON file.

```bash
qualibrate config --auto-accept --project qcal \
    --calibration-library-folder "$PWD/qualibrate_nodes"
qualibrate start            # web UI: run single nodes or the full graph against the virtual QPU
```

On the default 2-qubit device the full QUAlibrate graph calibrates both qubits in about 27 s, with
results matching `qcal run`.

## Infrastructure

Every run is reproducible and queryable:

| Piece | What it does |
|---|---|
| `qcal.store.RunStore` | One folder per run with `meta.json` (run id, git commit, config hash, version, runtime, total shots), `config.yaml`, `results.parquet` (one row per qubit × node: success, shots, fit metrics, parameter updates), raw sweep data as Parquet, calibration state, ground truth and plots. |
| `qcal.store.load_history` | Concatenates results across runs into one DataFrame. This is the training data for drift forecasting and anomaly detection in stage 3. |
| `qcal.tracking` | Optional MLflow logging: config as params, per-qubit fit metrics, run metadata as tags, all run files as artifacts. |
| `Dockerfile`, `docker-compose.yml` | Non-root runner image; MLflow server (SQLite backend, pinned version) built from `docker/mlflow.Dockerfile`. |
| CI | Ruff lint/format, pytest on Python 3.11 and 3.12 (including the MLflow test; QUAlibrate tests run on 3.12), Docker image builds. |

## Drifting device

Real qubits do not stay calibrated. `qcal.sim.DriftingQPU` adds a wall clock to the virtual QPU.
Each shot takes `rep_time` (200 µs by default), and the hidden parameters drift underneath:

- **Frequency.** An Ornstein-Uhlenbeck wander (15 kHz std, 2 h correlation time) plus a slow random
  walk. On qubits with a two-level-system (TLS) defect, a telegraph signal also shifts the frequency
  by 40–120 kHz while the TLS is on.
- **T1.** Log-normal fluctuations (1 h correlation time), and lower while a TLS is on. T2 follows
  T1 at fixed pure dephasing.
- **Drive strength.** A slow random walk (e.g. amplifier gain), which detunes the calibrated
  π-pulse amplitude.

All processes are stepped exactly, so results do not depend on step size. The truth is recorded
every minute, for scoring only. `python experiments/drift_day.py` draws one simulated day:

![One simulated day of drift](docs/img/drift_day.png)

The drift parameters are plausible orders of magnitude for transmons, not fitted to a specific
device.

## Roadmap

1. **Stage 1 (done):** virtual QPU, spectroscopy → Rabi → Ramsey, graph runner, tests, CI.
2. **Stage 2:** ✅ DRAG, readout discrimination, randomized benchmarking, fitted plots; ✅ Parquet run
   store, MLflow tracking, Docker; ✅ QUAlibrate node library and graph.
3. **Stage 3, ML:** ✅ drifting device; adaptive/Bayesian experiment design vs grid sweeps (fewer shots);
   drift forecasting to decide *when* to recalibrate vs a fixed schedule; anomaly detection on
   calibration history. Each one benchmarked against its baseline.
4. **Stage 4:** monitoring dashboard and write-up.

## Limitations

The simulator models single, uncoupled qubits with Markovian noise. It has no crosstalk, no flux
noise spectrum and no resonator dynamics. Single-shot IQ readout and the averaged readout
(assignment errors p01/p10) are separate hidden models, so they are not mutually consistent.
RB error estimates vary by about ±40% between RB seeds at this sequence count. Results show the pipeline works; they
say nothing about performance on real hardware.

## License

MIT
