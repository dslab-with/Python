#!/usr/bin/env python3
"""
Contextual Multi-armed Bandit simulation (linear-Gaussian environment).

Algorithms:
  - LinUCB (disjoint per-arm linear model)
  - Linear Thompson Sampling (disjoint per-arm linear model)

Run:
  python contextual_bandit_sim.py --algo linucb --T 2000 --K 5 --d 10 --runs 50
  python contextual_bandit_sim.py --algo thompson --T 2000 --K 5 --d 10 --runs 50
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


def _set_seed(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


@dataclass(frozen=True)
class LinearGaussianBanditEnv:
    """
    Linear contextual bandit with K arms and d-dimensional contexts.

    At each round t:
      x_t ~ N(0, I_d)
      r_t(a) = x_t^T theta_a + eps, eps ~ N(0, noise_std^2)

    Regret is computed w.r.t. expected reward (noise-free):
      regret_t = max_a x_t^T theta_a - x_t^T theta_{chosen}
    """

    K: int
    d: int
    noise_std: float = 0.1
    theta_scale: float = 1.0

    def init(self, rng: np.random.Generator) -> Dict[str, np.ndarray]:
        thetas = rng.normal(0.0, self.theta_scale, size=(self.K, self.d))
        return {"thetas": thetas}

    def sample_context(self, rng: np.random.Generator) -> np.ndarray:
        return rng.normal(0.0, 1.0, size=(self.d,))

    def expected_reward(self, state: Dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
        return state["thetas"] @ x  # shape (K,)

    def step(
        self, rng: np.random.Generator, state: Dict[str, np.ndarray], x: np.ndarray, a: int
    ) -> Tuple[float, float]:
        mu = float(state["thetas"][a] @ x)
        r = mu + float(rng.normal(0.0, self.noise_std))

        mus = self.expected_reward(state, x)
        regret = float(np.max(mus) - mus[a])
        return r, regret


class LinUCB:
    def __init__(self, K: int, d: int, alpha: float = 1.0, lam: float = 1.0):
        self.K = K
        self.d = d
        self.alpha = float(alpha)
        self.lam = float(lam)

        self.As = np.stack([self.lam * np.eye(d) for _ in range(K)], axis=0)  # (K,d,d)
        self.bs = np.zeros((K, d), dtype=float)  # (K,d)

    def select(self, x: np.ndarray) -> int:
        # Compute p_a = x^T theta_hat + alpha * sqrt(x^T A^{-1} x)
        p = np.empty(self.K, dtype=float)
        for a in range(self.K):
            A_inv = np.linalg.inv(self.As[a])
            theta_hat = A_inv @ self.bs[a]
            s = np.sqrt(float(x @ A_inv @ x))
            p[a] = float(x @ theta_hat) + self.alpha * s
        return int(np.argmax(p))

    def update(self, a: int, x: np.ndarray, r: float) -> None:
        self.As[a] += np.outer(x, x)
        self.bs[a] += r * x


class LinearThompsonSampling:
    def __init__(self, K: int, d: int, v: float = 0.5, lam: float = 1.0, rng: np.random.Generator | None = None):
        self.K = K
        self.d = d
        self.v = float(v)
        self.lam = float(lam)
        self.rng = rng if rng is not None else np.random.default_rng()

        self.As = np.stack([self.lam * np.eye(d) for _ in range(K)], axis=0)  # (K,d,d)
        self.bs = np.zeros((K, d), dtype=float)  # (K,d)

    def select(self, x: np.ndarray) -> int:
        p = np.empty(self.K, dtype=float)
        for a in range(self.K):
            A_inv = np.linalg.inv(self.As[a])
            mu = A_inv @ self.bs[a]
            cov = (self.v ** 2) * A_inv
            theta_samp = self.rng.multivariate_normal(mean=mu, cov=cov)
            p[a] = float(x @ theta_samp)
        return int(np.argmax(p))

    def update(self, a: int, x: np.ndarray, r: float) -> None:
        self.As[a] += np.outer(x, x)
        self.bs[a] += r * x


def simulate(
    algo: str,
    T: int,
    K: int,
    d: int,
    runs: int,
    seed: int,
    noise_std: float,
    theta_scale: float,
    alpha: float,
    lam: float,
    v: float,
) -> Dict[str, np.ndarray]:
    env = LinearGaussianBanditEnv(K=K, d=d, noise_std=noise_std, theta_scale=theta_scale)

    regrets = np.zeros((runs, T), dtype=float)
    rewards = np.zeros((runs, T), dtype=float)

    for run in range(runs):
        rng = _set_seed(seed + run)
        state = env.init(rng)

        if algo == "linucb":
            agent = LinUCB(K=K, d=d, alpha=alpha, lam=lam)
        elif algo == "thompson":
            agent = LinearThompsonSampling(K=K, d=d, v=v, lam=lam, rng=rng)
        else:
            raise ValueError(f"Unknown algo: {algo}")

        for t in range(T):
            x = env.sample_context(rng)
            a = agent.select(x)
            r, reg = env.step(rng, state, x, a)
            agent.update(a, x, r)

            rewards[run, t] = r
            regrets[run, t] = reg

    return {
        "rewards": rewards,
        "regrets": regrets,
        "avg_reward": rewards.mean(axis=0),
        "avg_regret": regrets.mean(axis=0),
        "avg_cum_reward": rewards.mean(axis=0).cumsum(),
        "avg_cum_regret": regrets.mean(axis=0).cumsum(),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Contextual bandit simulation (linear-Gaussian).")
    p.add_argument("--algo", choices=["linucb", "thompson"], default="linucb")
    p.add_argument("--T", type=int, default=2000)
    p.add_argument("--K", type=int, default=5)
    p.add_argument("--d", type=int, default=10)
    p.add_argument("--runs", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)

    # Environment params
    p.add_argument("--noise-std", type=float, default=0.1)
    p.add_argument("--theta-scale", type=float, default=1.0)

    # Algorithm params
    p.add_argument("--alpha", type=float, default=1.0, help="LinUCB exploration coefficient.")
    p.add_argument("--lam", type=float, default=1.0, help="Ridge regularization strength.")
    p.add_argument("--v", type=float, default=0.5, help="Thompson sampling posterior scale.")

    args = p.parse_args()

    out = simulate(
        algo=args.algo,
        T=args.T,
        K=args.K,
        d=args.d,
        runs=args.runs,
        seed=args.seed,
        noise_std=args.noise_std,
        theta_scale=args.theta_scale,
        alpha=args.alpha,
        lam=args.lam,
        v=args.v,
    )

    avg_final_cum_regret = float(out["avg_cum_regret"][-1])
    avg_final_cum_reward = float(out["avg_cum_reward"][-1])
    avg_regret_last = float(out["avg_regret"][-200:].mean()) if args.T >= 200 else float(out["avg_regret"].mean())

    print("=== Contextual Bandit Simulation ===")
    print(f"algo={args.algo}  T={args.T}  K={args.K}  d={args.d}  runs={args.runs}  seed={args.seed}")
    print(f"noise_std={args.noise_std}  theta_scale={args.theta_scale}  lam={args.lam}")
    if args.algo == "linucb":
        print(f"alpha={args.alpha}")
    else:
        print(f"v={args.v}")
    print("-----------------------------------")
    print(f"avg_final_cum_regret = {avg_final_cum_regret:.4f}")
    print(f"avg_final_cum_reward = {avg_final_cum_reward:.4f}")
    print(f"avg_regret_last_window = {avg_regret_last:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

