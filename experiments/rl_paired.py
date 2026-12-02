"""Paired comparison on the RL test days: per-episode return of the best PPO seed minus the best
baseline (chosen in hindsight), on the same 200 surrogate days. Writes results/stage4c_paired.csv."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from rl_scheduler import EVAL_EPISODES, EVAL_SEED, AgentPolicy, baselines
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from qcal.ml.rl_scheduler import RecalibrationEnv

ROOT = Path(__file__).resolve().parents[1]


def returns(policy, lam: float) -> np.ndarray:
    env = RecalibrationEnv(lam=lam)
    out = []
    for ep in range(EVAL_EPISODES):
        obs, _ = env.reset(seed=EVAL_SEED + ep)
        done, total = False, 0.0
        while not done:
            obs, r, done, _, _ = env.step(policy(obs, env))
            total += r
        out.append(total)
    return np.array(out)


def main() -> None:
    df = pd.read_csv(ROOT / "results" / "stage4c_rl.csv")
    rows = []
    for lam, g in df.groupby("lam"):
        best_ppo = g[g.kind == "ppo"].sort_values("return").iloc[-1]
        best_base = g[g.kind != "ppo"].sort_values("return").iloc[-1]
        path = ROOT / "results" / "stage4c_agents" / f"ppo_lam{lam:g}_s{int(best_ppo.train_seed)}"
        vn = VecNormalize.load(
            str(path) + "_vecnormalize.pkl", DummyVecEnv([lambda lam=lam: RecalibrationEnv(lam=lam)])
        )
        vn.training = False
        r_ppo = returns(AgentPolicy(PPO.load(path), vn), lam)
        r_base = returns(baselines()[best_base.policy], lam)
        d = r_ppo - r_base
        rows.append(dict(lam=lam, ppo=best_ppo.policy, baseline=best_base.policy,
                         mean_diff=d.mean(), se_diff=d.std(ddof=1) / np.sqrt(len(d)),
                         frac_days_ppo_better=float((d > 0).mean())))  # fmt: skip
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "stage4c_paired.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
