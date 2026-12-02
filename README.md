# ml-qubit-calibration-pipeline

Automated calibration of superconducting qubits on a **simulated quantum processor**, built the way a
production calibration stack is built: a dependency graph of calibration experiments, a versioned
calibration state, tests and CI. On top of it sit MLOps infrastructure and ML methods that make
calibration cheaper and keep a drifting device calibrated.

> Status: **stage 4 complete**.
> - **Calibration.** Six calibration nodes with fitted plots and randomized benchmarking, running
>   standalone or inside QUAlibrate.
> - **Infrastructure.** Parquet run store, MLflow tracking, Docker, tests and CI.
> - **ML on a drifting device.**
>   - Adaptive Bayesian Ramsey: 1.6–3× more accurate per shot than the best-tuned grid sweep.
>   - Forecast-driven recalibration tracker: about 6× less frequency error than hourly full
>     Ramsey, at a quarter of the overhead. It flagged every TLS frequency jump.
> - **QEC and RL (stage 4).**
>   - Surface vs qLDPC codes: BB [[144,12,12]] with BP+OSD has about 8× lower logical error than
>     surface d = 11 at p = 1%, with 10× fewer qubits. Plain BP fails on surface codes, and matching
>     does not apply to qLDPC codes.
>   - Calibration → logical errors: poor calibration raises logical errors 2.4–5× on small
>     codes, and a noise-aware decoder recovers up to 5×.
>   - RL recalibration scheduler: matches the forecast tracker; about 10% better at equal overhead
>     on 6 qubit-days, which is suggestive only.
> - **Next:** stage 5, monitoring dashboard and write-up.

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

## Adaptive frequency re-calibration

After a drift or a TLS switch, the frequency has to be found again. The standard `ramsey` node
spends the same shots on every delay of a fixed sweep. `adaptive_ramsey` (in `qcal.ml.bayes_ramsey`)
instead:

1. Keeps a Bayesian posterior over the detuning. The prior width is how far the frequency may have
   moved.
2. Before each batch of 50 shots, picks the delay and the phase of the second π/2 pulse that
   minimise the **expected posterior variance** after the batch. This is one-step Bayes-optimal
   experiment design.
3. Measures every batch at φ and φ + π (25 shots each). Errors in the fringe offset then cancel
   instead of looking like a frequency shift.
4. Stops at a target precision (e.g. 1 kHz) or at its shot budget. The posterior std it reports is
   its own error bar.

Two systematics had to be modelled to keep that error bar honest:

- **Pulse phase.** The π/2 pulses add a fixed ~0.07 rad phase (from the third transmon level). At
  40 µs delays, that looks like a 0.5 kHz frequency error. `ramsey_phase_reference` measures it once
  after a full calibration (80k shots, one time).
- **Fringe offset.** At long delays, small errors in the offset bias the frequency. The φ / φ + π
  pairing removes this to first order.

**Benchmark** (`python experiments/adaptive_vs_grid.py`, ~25 min on 2 CPU cores):
- Setup: 3 random devices × 2 qubits × 12 random frequency offsets (std 50 kHz). The score is the
  RMSE of the new frequency against the hidden truth.
- Baseline: the grid sweep at 32 settings (detuning × points × maximum delay). We show its best
  setting **chosen in hindsight on the same trials**, which favours the grid, and its median setting.
- Data: raw results in `results/stage3b_adaptive_vs_grid.csv`; summary with 95% bootstrap CIs in
  `results/stage3b_summary.csv`.

| Shots per re-calibration | Adaptive, RMSE (kHz) | Grid, best setting | Grid, median setting |
|---:|---:|---:|---:|
| 500 | 1.18 [0.84, 1.52] | 2.33 [1.78, 2.88] | 8.6 |
| 1,000 | 0.50 [0.41, 0.58] | 1.49 [1.19, 1.79] | 3.3 |
| 2,000 | 0.58 [0.40, 0.77] | 0.95 [0.76, 1.13] | 2.7 |
| 5,000 | 0.25 [0.21, 0.30] | 0.65 [0.48, 0.81] | 1.8 |
| 20,000 | 0.14 [0.11, 0.16] | 0.34 [0.29, 0.40] | 1.1 |

![Adaptive vs grid Ramsey](docs/img/adaptive_vs_grid.png)

What this shows:

- **Accuracy.** At every budget, the adaptive estimator is about 1.6–3× more accurate than the best
  grid setting. The 95% CIs separate at every budget except 2,000 shots, where they touch.
- **Shots.** It reaches ≈1 kHz with 500–1,000 shots. The hindsight-best grid needs ≈2,000; the
  median grid setting does not get there within 20,000.
- **Early stopping.** With a 1 kHz target, it used 848 shots on average (≈0.17 s of device time at
  200 µs per shot), and the RMSE was 0.99 kHz. That compares with 201,000 shots (≈40 s) for the
  stage-1 Ramsey node.
- **No tuning.** The grid's accuracy depends strongly on the setting (detuning, points, maximum
  delay). The adaptive method needs only T2* and a prior width.

Caveats:

- **Error bars.** The reported uncertainty is slightly overconfident: 92% of errors fall within
  2σ, where 95% would be ideal.
- **Accuracy floor.** Around 0.1 kHz remains, from fixed model assumptions (T2*, pulse timing).
- **Scope.** All of this is on the simulator, with a known T2* and a Gaussian prior that contains
  the true offset.

## When to recalibrate: a forecast-driven tracker

A fixed recalibration schedule either wastes device time or lets the frequency drift away.
`qcal.ml.drift_tracker.FrequencyTracker` decides per qubit:

- **Forecast.** Between checks the frequency is a random walk, so its uncertainty grows as
  var_post + q·Δt.
- **Learned drift rate.** The rate q is learned from the tracker's own calibration history by
  **empirical Bayes**: the q that maximises the marginal likelihood of all past check data.
  - A log-normal prior and a cap on interval growth keep this loop stable. Without them, a few
    quiet early checks collapsed q 20× in testing.
- **When to check.** The next check is due when the forecast std reaches a threshold (2, 3 or
  5 kHz).
- **The check.** An adaptive Bayesian Ramsey whose prior is the forecast: narrow, so few shots
  are needed.
- **Jump detection.** The prior also includes a 1% "the frequency jumped" component, 150 kHz
  wide. Its posterior probability (a Bayes factor) is the anomaly score.
  - Each check starts with two short sentinel delays (2 and 5 µs). Without them, a jump that is a
    multiple of 1/t is an exact alias at the long delays the design prefers, and was missed in
    testing.

**Experiment** (`python experiments/recalibration_policies.py`, about 2 h on 2 CPU cores):
- 3 devices × 2 qubits on the drifting device, 24 simulated hours each. q1 on every device has a TLS
  defect.
- Every policy starts from the same calibration and sees **the same hidden drift** (common random
  numbers from the drift tape).
- Error is the calibration state's frequency minus the true frequency, sampled every minute.
- Overhead is the fraction of device time spent calibrating.
- Data: `results/stage3c_policies.csv` (per device × qubit × policy), `results/stage3c_summary.csv`,
  `results/stage3c_tracker_events.csv` and `results/stage3c_jump_detection.csv`.

| Policy (mean over 6 qubits) | RMS error (kHz) | p95 error (kHz) | Time with error > 5 kHz | Overhead (% device time) |
|---|---:|---:|---:|---:|
| Full Ramsey (stage-1 node) every 60 min | 17.1 | 39.4 | 55% | 1.07 |
| Full Ramsey every 240 min | 24.5 | 42.9 | 72% | 0.23 |
| Tuned grid, 5k shots, every 5 min | 6.7 | 7.3 | 14% | 0.34 |
| Tuned grid, 5k shots, every 30 min | 13.2 | 34.2 | 44% | 0.055 |
| Adaptive Ramsey every 2 min | 3.9 | 4.7 | 4.0% | 0.14 |
| Adaptive Ramsey every 10 min | 7.9 | 10.3 | 26% | 0.028 |
| Adaptive Ramsey every 30 min | 13.2 | 33.9 | 45% | 0.009 |
| **Tracker, 2 kHz threshold** | **2.8** | **3.4** | **0.9%** | 0.27 |
| **Tracker, 3 kHz threshold** | **4.1** | **5.0** | **4.9%** | 0.086 |
| **Tracker, 5 kHz threshold** | **6.7** | **8.2** | **19%** | 0.022 |

![Error vs overhead for each policy](docs/img/recalibration_policies.png)

![What each policy believes on a TLS qubit](docs/img/tracker_timeline.png)

What this shows:

- **Against standard practice.** Full Ramsey every hour leaves 17 kHz RMS error at 1.07% overhead.
  The 2 kHz tracker leaves 2.8 kHz at 0.27%: about 6× less error at a quarter of the device time.
  It also beats the tuned 5k-shot grid every 5 minutes on both error and overhead. Most of this gain
  comes from the cheap adaptive checks of stage 3b.
- **Against a well-chosen fixed adaptive schedule, the gain is modest.**
  - On the drift-only qubits (q0), the 3 kHz tracker matches adaptive-every-2-min accuracy
    (2.29 vs 2.18 kHz RMS) with about 35% less calibration time (0.107% vs 0.163%).
  - At the 5 kHz threshold it beats adaptive-every-10-min on both error and overhead.
  - Its practical value is that it finds the cadence itself, from the learned drift rate. A fixed
    schedule has to be tuned per qubit by hand.
- **Jump detection.** Over 3 device-days, 31 TLS switches fell between consecutive tracker
  checks.
  - Detected at all three thresholds: 31 of 31 (2 kHz), 31 of 31 with 1 false alarm (3 kHz), and 30
    of 30 (5 kHz).
  - The flags make these events available as anomalies in the calibration history.
- **Where the error comes from.** On TLS qubits (q1), the remaining error comes mostly from the
  minutes between a switch and the next check (RMS 5.9 kHz for q1 vs 2.3 kHz for q0 at the 3 kHz
  threshold). Detecting switches faster would need more frequent checks or a signal from user jobs.

Caveats:

- **Simulator.** These are simulated devices with a known drift model.
- **What the tracker assumes.** Its forecast assumes a random walk, which matches the
  short-timescale behaviour of the simulated OU drift. It also needs a prior drift rate within
  about an order of magnitude of the truth.
- **Scope.** Only the frequency is tracked; drive-strength (π-amplitude) drift is not.

## Quantum error correction: surface vs qLDPC codes, matching vs LDPC decoders

`qcal.qec` adds a quantum error correction layer:

- **Codes.** Rotated surface codes, and IBM's bivariate bicycle (BB) quantum LDPC codes built from
  Table 3 of Bravyi et al. (2024). Logical operators are computed over GF(2), and every BB code
  reproduces the paper's [[n, k]].
- **Memory experiments.** The circuit builder turns any CSS code into a Stim memory experiment.
- **Decoders behind one interface:**
  - minimum-weight perfect matching (PyMatching 2);
  - union-find;
  - the decoder family from classical LDPC codes in wireless (5G): belief propagation (BP),
    BP + ordered-statistics decoding (BP+OSD), BP + localised statistics decoding (BP+LSD), and
    BP + union-find (belief-find), all from the `ldpc` package.

**Benchmark** (`python experiments/qec_benchmark.py`, ~2.5 h on 2 CPU cores):
- Codes: surface d = 3–11 and BB [[72,12,6]], [[90,8,10]], [[144,12,12]].
- Decoders: all 6, wherever applicable.
- Error rates: 9 values of p.
- Each run is a memory experiment of d rounds, with **phenomenological noise**: data errors and
  measurement errors, both at rate p, applied identically to every code.
- Sampling stops at 100 failures, 200k shots or 25 s of decoding per point.
- Results: `results/stage4a_qec.csv` (405 points), with 95% Wilson intervals.

Logical error rate per round per logical qubit. Matching is used for surface codes and BP+OSD for BB
codes; "<" marks an upper bound when no failure was seen:

| Code | Physical qubits per logical | p = 0.5% | p = 1% | p = 2% |
|---|---:|---:|---:|---:|
| surface d = 5 | 49 | 1.6e-4 | 1.1e-3 | 8.2e-3 |
| surface d = 7 | 97 | 2.2e-5 | 2.9e-4 | 4.1e-3 |
| surface d = 9 | 161 | 1.6e-6 | 8.4e-5 | 2.0e-3 |
| surface d = 11 | 241 | 4.4e-7 (1 failure) | 2.1e-5 | 1.3e-3 |
| BB [[72,12,6]] | 12 | 1.4e-5 | 1.1e-4 | 1.0e-3 |
| BB [[90,8,10]] | 22.5 | 4.4e-7 (2 failures) | 4.6e-6 | 1.9e-4 |
| BB [[144,12,12]] | 24 | < 1e-6 | 2.6e-6 | 2.4e-5 |

![Surface vs BB codes](docs/img/qec_codes.png)

![Decoders compared](docs/img/qec_decoders.png)

What this shows:

- **qLDPC codes need far fewer qubits.**
  - At p = 1%, [[144,12,12]] has about 8× lower logical error than surface d = 11, with 10× fewer
    physical qubits per logical qubit (24 vs 241).
  - At p = 2% the gap is about 50×.
  - This agrees in direction with Bravyi et al. (2024), whose numbers are for full circuit-level
    noise and are not directly comparable.
- **Sanity check.** Matching on surface codes gives curves that converge near p ≈ 3%. That
  matches the known threshold for this noise model, 2.93% (Wang, Harrington and Preskill, 2003).
- **Decoders on surface codes.** BP+OSD, BP+LSD and belief-find reach about the same accuracy as
  matching, but are 100–1,000× slower here: 5 ms vs 4 µs per shot at d = 11. Part of that gap is
  per-shot Python overhead in our wrapper.
- **Plain BP fails on surface codes.** Its failure rate *rises* with distance, e.g. 1.4% at d = 5 vs
  8.0% at d = 11 at p = 1%. That is the classic degeneracy problem, and the reason for OSD-style
  post-processing.
- **BB codes need the LDPC decoders.**
  - Matching cannot be used: each error flips three checks of a type, so there is no matching graph.
  - Union-find without soft information is 10–1,000× worse, and worst on the larger codes (14× on
    [[72,12,6]], 840× on [[144,12,12]] at p = 1%).
  - On [[144,12,12]] at p = 1%, BP+OSD (3.7e-4 failures per run) and belief-find (3.1e-4) beat
    plain BP (3.5e-3) by about 10×, and BP+LSD (1.4e-3) by about 4×. We ran LSD only at order 0;
    higher orders may close that gap.

Caveats:

- **Noise model.** Phenomenological noise is more optimistic than circuit-level noise, and it
  ignores each code's real syndrome-extraction circuit. The depth-7 BB circuit of Bravyi et al. is
  not modelled.
- **Unequal sample sizes.** Shots differ between points: slow decoders got fewer within the time
  cap. Points with no observed failures are upper bounds, not zeros.
- **Per-logical normalisation.** It assumes failures are spread evenly over rounds and logical
  qubits.

References (all checked against the source):

- Bravyi, Cross, Gambetta, Maslov, Rall and Yoder, "High-threshold and low-overhead fault-tolerant
  quantum memory", Nature 627, 778 (2024), arXiv:2308.07915.
- Roffe, White, Burton and Campbell, "Decoding across the quantum low-density parity-check code
  landscape", Phys. Rev. Research 2, 043423 (2020), arXiv:2005.07016.
- Hillmann, Berent, Quintavalle, Eisert, Wille and Roffe, "Localized statistics decoding for
  quantum low-density parity-check codes", Nature Communications 16, 8214 (2025),
  arXiv:2406.18655.
- Higgott and Gidney, "Sparse Blossom: correcting a million errors per core second with
  minimum-weight matching", Quantum 9, 1600 (2025), arXiv:2303.15933.
- Wang, Harrington and Preskill, "Confinement-Higgs transition in a disordered gauge theory and the
  accuracy threshold for quantum memory", Annals of Physics 303, 31 (2003), arXiv:quant-ph/0207088.

## From calibration quality to logical error rate

This connects the stage-3 calibration policies to the stage-4a codes.

**Noise model.**
- A frequency left miscalibrated by δ rotates the qubit's frame by 2πδT in each syndrome round of
  length T. With Pauli twirling, that becomes a Z error with probability sin²(πδT).
- So each data qubit's dephasing per round is p_i = 0.3% + sin²(πδ_i · 1 µs). Measurement error
  is 0.3%.
- The δ_i come from the **per-minute frequency errors each policy actually left** during the
  24 h stage-3c runs (3 devices × 2 qubits). `results/stage3c_error_traces.parquet` holds them; the
  rerun reproduces the stage-3c RMS values to 1e-15 kHz.
- A device snapshot gives every data qubit a δ drawn from those errors.

**Experiment** (`python experiments/calibration_to_qec.py`, ~45 min on 2 CPU cores):
- Per policy and code: 50 snapshots × 4,000 shots = 200k shots of an X-basis memory, d rounds.
- On surface d = 5 and BB [[72,12,6]], the same shots are decoded three times: with the true
  per-qubit noise, with only the average noise level, and assuming no miscalibration ("naive").
- Results: `results/stage4b_calibration_qec.csv`, with 95% Wilson intervals.

Logical failures in 200k shots (decoder given the true noise):

| Calibration policy (mean dephasing per round) | surface d = 5 | surface d = 7 | BB [[72,12,6]] | BB [[144,12,12]] |
|---|---:|---:|---:|---:|
| Perfect calibration (0.30%) | 47 | 4 | 38 | 2 |
| Full Ramsey every 60 min (0.71%) | 118 | 20 | 91 | 1 |
| Tuned grid every 5 min (0.36%) | 37 | 3 | 36 | 2 |
| Adaptive every 10 min (0.38%) | 53 | 4 | 58 | 0 |
| Tracker, 5 kHz (0.36%) | 37 | 4 | 36 | 0 |
| Tracker, 3 kHz (0.32%) | 25 | 3 | 30 | 0 |

![Calibration policy to logical error](docs/img/calibration_to_qec.png)

What this shows:

- **Poor calibration costs logical fidelity on small and medium codes.** Hourly full Ramsey
  leaves heavy-tailed frequency errors (TLS jumps included). That raises logical failures 2.4×
  on BB [[72,12,6]] (91 vs 38), 2.5× on surface d = 5 (118 vs 47) and about 5× on surface d = 7
  (20 vs 4).
- **The good policies cannot be told apart from perfect calibration here.** That covers the
  tracker and the frequent grid and adaptive checks. With about 30–50 failures per cell, the
  intervals are about ±30%.
  - For example, the tracker's 25 against perfect's 47 on surface d = 5 is within what chance
    allows: 4a predicts about 32 for perfect.
- **The large BB code absorbs it.** [[144,12,12]] saw at most 2 failures under every policy: with
  distance 12, a few badly miscalibrated qubits are not enough.
- **The decoder's noise model matters as much as calibration when noise is uneven.** Under hourly
  calibration:
  - BB [[72,12,6]] with BP+OSD: 91 failures when the decoder is given each qubit's true noise,
    against 495 (average level) and 466 (naive), i.e. **5× fewer**.
  - Surface d = 5 with matching: 118 against 201 and 219, about 1.8× fewer.
  - Under the tracker, the noise is nearly uniform and the gap mostly disappears.
  - In practice, a calibration stack can supply these per-qubit estimates. The true-noise decoder
    here is an oracle, so it is an upper bound on that benefit.

Caveats:

- **Noise approximations.** Coherent phase errors are Pauli-twirled, T = 1 µs is assumed, and the
  noise is phenomenological.
- **Independent qubits.** δ_i are drawn independently per qubit from a pool of 6 simulated qubits'
  traces.
- **Two-level-system qubits.** Half the pool comes from qubits with a TLS defect, which is
  pessimistic for a real chip.

## Reinforcement learning for when to recalibrate

`qcal.ml.rl_scheduler` trains PPO (Stable-Baselines3) to decide when to check a qubit's frequency.

**How it trains.** One simulated day takes minutes, far too slow for RL, so the agent trains on a
fast **surrogate**:

- Ground truth is the *same* drift generator as the simulator (`DriftTape`).
- Drift parameters are randomised per episode, so the agent has to infer its qubit's drift rate.
- A check returns the true frequency ± 1 kHz, the precision the tracker's checks reached in
  stage 3c.
- Every 30 s the agent chooses "wait" or "check".
- Reward = −(accumulated squared frequency error) − λ per check, where λ is the price of device
  time.
- The agent observes only its own measurements: time since its last check, a forecast variance,
  the last innovation, a running drift-rate estimate and jump flags.

Two training problems came up and were fixed:

- **Collapse to constant checking.** A first version let the agent choose a wait length per
  decision. Discounting per decision rather than per unit of time made short waits look cheap, and
  PPO collapsed to checking every 30 s. Fixed 30 s steps solved this.
- **Unstable training.** Returns peaked and then degraded. So every 250k steps the agent is scored
  on separate validation days, and the best checkpoint is kept.

**Experiment** (`python experiments/rl_scheduler.py`, ~1.5 h on 2 cores; `python experiments/rl_paired.py`):
- Setup: 4 check prices λ × 2 training seeds × 2M steps.
- Test: 200 held-out surrogate days. Baselines: 8 fixed intervals, plus the tracker's threshold
  rule at 5 thresholds, with a learned or a true (oracle) drift rate.
- Results: `results/stage4c_rl.csv` and `results/stage4c_paired.csv`.

Paired difference on the same 200 days: best PPO seed minus the best baseline, which was chosen in
hindsight. Higher return is better.

| λ (price per check) | Best baseline | PPO − baseline (return) | Days PPO better |
|---:|---|---:|---:|
| 0.3 | fixed, every 60 s | **+32.5 ± 8.0** | 71% |
| 1 | fixed, every 120 s | −2 ± 31 | 62% |
| 3 | fixed, every 240 s | +25 ± 46 | 61% |
| 10 | fixed, every 480 s | **−458 ± 109** | 50% |

![RL vs baselines on the surrogate](docs/img/rl_scheduler.png)

**On the full simulator.** `RLScheduledTracker` runs the stage-3c tracker's real checks but lets the
agent decide when. It ran on the same 3 devices × 24 h, with the same hidden drift, as the stage-3c
policies (`results/stage3c_policies_rl.csv`).

| Policy (mean over 6 qubits) | RMS error (kHz) | Overhead (% device time) | TLS switches caught |
|---|---:|---:|---:|
| Tracker, 5 kHz | 6.7 | 0.022 | 30 / 30 |
| PPO, λ = 1 | 4.7 | 0.048 | 31 / 31 (+1 false alarm) |
| Tracker, 3 kHz | 4.1 | 0.086 | 31 / 31 (+1) |
| PPO, λ = 0.3 | 3.3 | 0.126 | 31 / 31 (+5) |
| Adaptive Ramsey every 2 min | 3.9 | 0.140 | (no detection) |
| Tracker, 2 kHz | 2.8 | 0.27 | 31 / 31 |

![Policies including RL on the full simulator](docs/img/recalibration_policies_rl.png)

What this shows:

- **On the surrogate, PPO roughly matches the best fixed interval, not much more.** It wins clearly
  only when checks are cheap (λ = 0.3, +4σ). It ties at λ = 1 and 3, and it is clearly worse when
  checks are expensive (λ = 10). There, a good policy checks rarely, so each episode gives few
  decisions to learn from.
  - The two training seeds can differ a lot: at λ = 3, returns of −2,153 vs −3,335.
- **The tracker's threshold rule loses to the best fixed interval on the surrogate at every λ.**
  The surrogate charges a fixed price per check. It leaves out the tracker's real advantage, which is
  cheaper checks thanks to a narrow forecast prior, and the rule itself ignores the risk of a TLS
  jump.
- **Trained only on the surrogate, PPO transfers to the full simulator.** Its two operating points
  lie on or slightly below the tracker's error-vs-overhead curve:
  - 3.3 kHz at 0.126%, where interpolating between the tracker's 2 and 3 kHz settings gives about
    3.6 kHz;
  - 4.7 kHz at 0.048%, where the interpolated tracker gives about 5.2 kHz.
  - That is about 10% better, on 6 qubit-days with no confidence interval: suggestive, not
    established.
- **Jump detection still works.** It is the tracker's own check, and it caught all 31 switches.
- **Verdict.** A simple, interpretable forecast rule gets nearly all of the benefit. RL is a match
  for it, not a replacement, and only after fixing the problem formulation and the training
  instability.

Caveats:

- **Optimistic seed choice.** The better PPO seed was chosen on the test days. The other seed is
  in `results/stage4c_rl.csv`.
- **Surrogate.** It assumes a fixed price and fixed precision per check.
- **Training budget.** 2 seeds and 2M steps per λ.

## Roadmap

1. **Stage 1 (done):** virtual QPU, spectroscopy → Rabi → Ramsey, graph runner, tests, CI.
2. **Stage 2:** ✅ DRAG, readout discrimination, randomized benchmarking, fitted plots; ✅ Parquet run
   store, MLflow tracking, Docker; ✅ QUAlibrate node library and graph.
3. **Stage 3, ML:** ✅ drifting device; ✅ adaptive/Bayesian experiment design vs grid sweeps (fewer shots);
   ✅ drift forecasting to decide *when* to recalibrate vs a fixed schedule; ✅ anomaly (jump) detection. Each one benchmarked against its baseline.
4. **Stage 4, QEC + RL:** ✅ surface vs qLDPC codes with matching vs LDPC-family decoders; ✅ calibration
   quality → logical error rate; ✅ RL recalibration scheduler.
5. **Stage 5:** monitoring dashboard and write-up.

## Limitations

The simulator models single, uncoupled qubits with Markovian noise. It has no crosstalk, no flux
noise spectrum and no resonator dynamics. Single-shot IQ readout and the averaged readout
(assignment errors p01/p10) are separate hidden models, so they are not mutually consistent.
RB error estimates vary by about ±40% between RB seeds at this sequence count. Results show the pipeline works; they
say nothing about performance on real hardware.

## License

MIT
