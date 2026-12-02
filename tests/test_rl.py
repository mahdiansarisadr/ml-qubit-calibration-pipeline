"""RL recalibration surrogate: a valid environment whose baselines behave as expected."""

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from qcal.ml.rl_scheduler import (  # noqa: E402
    FixedPolicy,
    RecalibrationEnv,
    ThresholdPolicy,
    effective_diffusion,
    evaluate,
)
from qcal.sim import DriftingQPU, DriftParams, DriftTape  # noqa: E402


def test_environment_passes_gymnasium_checks():
    from gymnasium.utils.env_checker import check_env

    check_env(RecalibrationEnv(lam=1.0), skip_render_check=True)


def test_surrogate_truth_is_the_simulator_drift():
    qpu = DriftingQPU.random(2, seed=5)
    qpu.idle(5000.0)
    d = qpu.drift["q1"]
    tape = DriftTape(d, np.random.default_rng([qpu.seed, 10_007, 1]))
    f = tape.frequency_shift(5000.0)
    assert np.isclose(qpu._base["q1"].f_q + f[-1], qpu.truth("q1").f_q)


def test_fixed_policy_checks_at_its_interval():
    r = evaluate(FixedPolicy(600), lam=1.0, episodes=2)
    assert abs(r["checks_per_day"] - 24 * 3600 / 600) <= 2


def test_cheaper_checks_mean_lower_error():
    often = evaluate(FixedPolicy(60), lam=1.0, episodes=5)
    rarely = evaluate(FixedPolicy(1800), lam=1.0, episodes=5)
    assert often["rms_khz"] < rarely["rms_khz"] and often["checks_per_day"] > rarely["checks_per_day"]


def test_threshold_rule_checks_more_on_faster_drift():
    slow = DriftParams(freq_ou_std=5e-6, freq_rw=1e-6)
    fast = DriftParams(freq_ou_std=25e-6, freq_rw=8e-6, freq_ou_tau=3600)
    assert effective_diffusion(fast) > effective_diffusion(slow)
    counts = []
    for params in (slow, fast):
        env = RecalibrationEnv(lam=1.0)
        obs, _ = env.reset(seed=0, options={"params": params})
        pol, done = ThresholdPolicy(3.0, oracle=True), False
        while not done:
            obs, _, done, _, info = env.step(pol(obs, env))
        counts.append(info["checks"])
    assert counts[1] > 2 * counts[0]
