"""Shared bandit interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Bandit(ABC):
    n_arms: int

    @abstractmethod
    def select(self, x: np.ndarray) -> tuple[int, float]:
        """Choose an arm for context x. Returns (arm, probability it was chosen)."""

    @abstractmethod
    def update(self, x: np.ndarray, arm: int, reward: float, prob: float) -> None:
        """Learn from the reward of the played arm only."""

    def diagnostics(self) -> dict:
        """Extra values logged at each log step (e.g. EXP3 weights)."""
        return {}


def iw_scale_fn(mode: bool | str, clip: float = 10.0):
    """Learning-rate multiplier from the played arm's probability.

    true    -> 1/p              (paper, Theorem 1; unbiased)
    false   -> 1                (biased toward the greedy arm)
    clipped -> min(1/p, clip)   (bounded; biased only for p < 1/clip)
    Works elementwise on arrays of probabilities (one per model).
    """
    if mode is True or mode == "true":
        return lambda p: 1.0 / np.asarray(p, dtype=np.float64)
    if mode is False or mode == "false":
        return lambda p: np.ones_like(np.asarray(p, dtype=np.float64))
    if mode == "clipped":
        if clip < 1:
            raise ValueError("iw_clip must be >= 1")
        return lambda p: np.minimum(1.0 / np.asarray(p, dtype=np.float64), clip)
    raise ValueError(f"importance_weighting must be true, false or 'clipped', got {mode!r}")


def epsilon_greedy_probs(scores: np.ndarray, gamma: float) -> tuple[np.ndarray, int]:
    """P(k) = (1 - gamma) 1[k = argmax] + gamma / K. Ties go to the lowest index."""
    k = len(scores)
    best = int(np.argmax(scores))
    p = np.full(k, gamma / k)
    p[best] += 1.0 - gamma
    return p, best
