# ml-qubit-calibration-pipeline

Automated calibration of superconducting qubits on a **simulated quantum processor**, built the way a
production calibration stack is built: a dependency graph of calibration experiments, a versioned
calibration state, tests and CI. Planned next: ML for faster calibration and drift handling, and MLOps
infrastructure around it.

> Status: **stage 1 of 4**. Virtual QPU + three calibration nodes + graph runner + tests/CI.

## Why

Superconducting qubits must be re-tuned constantly: their frequencies, pulse amplitudes and coherence
drift over hours. Calibration is done as a graph of experiments (Kelly et al., *Physical qubit
calibration on a directed acyclic graph*, arXiv:1803.03226), and open frameworks such as Quantum
Machines' [QUAlibrate](https://github.com/qua-platform/qualibrate) organise it the same way. This repo
reproduces that workflow end to end on a physics simulator, so the ML and infrastructure layers can be
developed and benchmarked without hardware.

## What's here (stage 1)

| Component | What it does |
|---|---|
| `qcal.sim.VirtualQPU` | 3-level transmons simulated with [QuTiP](https://qutip.org) (Lindblad master equation, exact propagators): detuning, anharmonicity, T1/T2 decoherence, readout assignment errors and shot noise. True parameters are hidden from calibration code. |
| `qcal.nodes.qubit_spectroscopy` | Coarse high-power sweep, then fine low-power sweep; Lorentzian fit → qubit frequency. |
| `qcal.nodes.rabi` | Amplitude sweep of a 20 ns pulse; cosine fit → π-pulse amplitude. |
| `qcal.nodes.ramsey` | π/2 – delay – π/2 with a deliberate 2 MHz detuning; damped-cosine fit → refined frequency and T2*. |
| `qcal.graph.CalibrationGraph` | Runs nodes in dependency order per qubit; a failed node skips its descendants. |
| `qcal.state.CalibrationState` | Calibrated parameters with timestamps and a full update history (JSON). |

Example results on a randomly generated 2-qubit device (`configs/default.yaml`, seed 7), compared with
the simulator's hidden true values:

| Qubit | Frequency error | π-amplitude error | T2* vs true T2 |
|---|---|---|---|
| q0 | < 1 kHz | +0.2% | 40.5 vs 39.2 µs |
| q1 | < 1 kHz | −0.3% | 45.7 vs 44.5 µs |

<p>
<img src="docs/img/q0_qubit_spectroscopy.png" width="32%">
<img src="docs/img/q0_rabi.png" width="32%">
<img src="docs/img/q0_ramsey.png" width="32%">
</p>

## Quick start

```bash
pip install -e ".[dev]"
qcal run --config configs/default.yaml      # writes runs/<timestamp>/{state,results,truth}.json + plots
pytest                                      # 12 tests, ~25 s
```

## Roadmap

1. **Stage 1 (done):** virtual QPU, spectroscopy → Rabi → Ramsey, graph runner, tests, CI.
2. **Stage 2:** full graph (DRAG, readout discrimination, randomized-benchmarking check); QUAlibrate
   node wrappers; data pipeline; MLflow tracking; Docker.
3. **Stage 3, ML:** drifting device; adaptive/Bayesian experiment design vs grid sweeps (fewer shots);
   drift forecasting to decide *when* to recalibrate vs a fixed schedule; anomaly detection on
   calibration history. Each one benchmarked against its baseline.
4. **Stage 4:** monitoring dashboard and write-up.

## Limitations

The simulator models single, uncoupled qubits with Markovian noise and square pulses. It has no
crosstalk, no flux noise spectrum and no resonator dynamics. Results show the pipeline works; they
say nothing about performance on real hardware.

## License

MIT
