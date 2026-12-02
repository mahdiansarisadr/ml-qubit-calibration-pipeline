"""Train PPO recalibration schedulers on the surrogate and compare them with baselines.

For each check price lambda, we train PPO (Stable-Baselines3, default MLP 64x64, normalised
observations and rewards, gamma 0.999 per 30 s step, GAE lambda 0.98) for `--steps` environment
steps, with `--seeds` training seeds. PPO training here is unstable: in a pilot, the return peaked
at 1M steps and then degraded. So every 250k steps the agent is scored on 40 validation days
(episode seeds 50000+), and the best checkpoint is kept. Each agent is then evaluated on 200
held-out test days (episode seeds 100000+). Its return is compared with:

- fixed intervals: all 8 waits;
- the threshold rule (learned q) at thresholds 1.5, 2, 3, 5 and 8 kHz;
- the threshold rule with the true q (oracle).

For each lambda, the "best baseline" is the baseline with the highest mean return on the same 200
days, chosen in hindsight. That favours the baselines.

Outputs:
- results/stage4c_rl.csv: one row per policy and lambda; agents per training seed;
- results/stage4c_agents/ppo_lam<lambda>_s<seed>.zip;
- docs/img/rl_scheduler.png.
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

from qcal.ml.rl_scheduler import WAITS, FixedPolicy, RecalibrationEnv, ThresholdPolicy, evaluate

ROOT = Path(__file__).resolve().parents[1]
EVAL_SEED, EVAL_EPISODES = 100_000, 200
GAMMA = 0.999  # per 30 s step: an effective horizon of ~8 h
VAL_SEED, VAL_EPISODES, VAL_EVERY = 50_000, 40, 250_000


class AgentPolicy:
    def __init__(self, model, vecnorm=None):
        self.model, self.vecnorm = model, vecnorm

    def __call__(self, obs, env) -> int:
        if self.vecnorm is not None:
            obs = self.vecnorm.normalize_obs(obs)
        return int(self.model.predict(obs, deterministic=True)[0])


def train_one(lam: float, seed: int, steps: int) -> dict:
    """Train PPO, keeping the checkpoint with the best return on validation days (episode seeds
    50000+, disjoint from the test days), then evaluate it once on the test days."""
    t0 = time.time()
    venv = make_vec_env(lambda: RecalibrationEnv(lam=lam), n_envs=8, seed=seed)
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, gamma=GAMMA)
    model = PPO("MlpPolicy", venv, seed=seed, verbose=0, n_steps=2048, batch_size=2048, gamma=GAMMA,
                gae_lambda=0.98, ent_coef=0.001)  # fmt: skip
    name = f"ppo_lam{lam:g}_s{seed}"
    path = ROOT / "results" / "stage4c_agents" / name
    best, curve = -np.inf, []
    for done in range(VAL_EVERY, steps + 1, VAL_EVERY):
        model.learn(VAL_EVERY, reset_num_timesteps=False)
        venv.training = False
        v = evaluate(AgentPolicy(model, venv), lam, VAL_EPISODES, VAL_SEED)["return"]
        venv.training = True
        curve.append((done, v))
        if v > best:
            best = v
            model.save(path)
            venv.save(str(path) + "_vecnormalize.pkl")
    model = PPO.load(path)
    vn = VecNormalize.load(str(path) + "_vecnormalize.pkl", make_vec_env(lambda: RecalibrationEnv(lam=lam)))
    vn.training = False
    r = evaluate(AgentPolicy(model, vn), lam, EVAL_EPISODES, EVAL_SEED)
    best_step = max(curve, key=lambda c: c[1])[0]
    print(f"lam {lam:g} seed {seed}: {r}, best checkpoint at {best_step} steps ({time.time() - t0:.0f} s)",
          flush=True)  # fmt: skip
    return dict(lam=lam, policy=f"ppo_s{seed}", kind="ppo", train_seed=seed, best_step=best_step, **r)


def baselines():
    out = {f"fixed_{int(w)}s": FixedPolicy(w) for w in WAITS}
    for thr in (1.5, 2, 3, 5, 8):
        out[f"threshold_{thr}kHz"] = ThresholdPolicy(thr)
        out[f"threshold_{thr}kHz_oracle_q"] = ThresholdPolicy(thr, oracle=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lams", type=float, nargs="+", default=[0.3, 1.0, 3.0, 10.0])
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    args = ap.parse_args()
    torch.set_num_threads(1)
    (ROOT / "results" / "stage4c_agents").mkdir(parents=True, exist_ok=True)
    rows = []
    for lam in args.lams:
        for name, pol in baselines().items():
            r = evaluate(pol, lam, EVAL_EPISODES, EVAL_SEED)
            rows.append(dict(lam=lam, policy=name, kind=name.split("_")[0], train_seed=-1, **r))
    jobs = [(lam, seed, args.steps) for lam in args.lams for seed in args.seeds]
    with Pool(2) as pool:
        rows += pool.starmap(train_one, jobs)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "stage4c_rl.csv", index=False)
    plot(pd.DataFrame(rows), ROOT / "docs" / "img" / "rl_scheduler.png")


def plot(df: pd.DataFrame, out: Path) -> None:
    lams = sorted(df.lam.unique())
    fig, axes = plt.subplots(1, len(lams), figsize=(4 * len(lams), 3.8), sharey=True)
    colors = {"fixed": "C0", "threshold": "C1", "ppo": "C3"}
    for ax, lam in zip(np.atleast_1d(axes), lams, strict=True):
        g = df[df.lam == lam]
        for kind, h in g.groupby("kind"):
            oracle = h.policy.str.contains("oracle")
            ax.scatter(h[~oracle].checks_per_day, h[~oracle].rms_khz, color=colors[kind], label=kind,
                       marker="*" if kind == "ppo" else "o", s=90 if kind == "ppo" else 25)  # fmt: skip
            if oracle.any():
                ax.scatter(h[oracle].checks_per_day, h[oracle].rms_khz, color=colors[kind],
                           marker="x", s=25, label="threshold (oracle q)")  # fmt: skip
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"check price lambda = {lam:g}", fontsize=9)
        ax.set_xlabel("checks per day")
        ax.grid(True, which="both", alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("RMS frequency error (kHz)")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.suptitle("RL scheduler vs baselines on 200 held-out surrogate days", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=120)


if __name__ == "__main__":
    main()
