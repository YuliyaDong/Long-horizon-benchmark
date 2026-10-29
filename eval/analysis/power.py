"""Power planning for clustered execution-horizon experiments.

The simulator separates independent task instances from repeated stochastic
runs.  Each instance receives a log-normal frailty multiplier shared by its
repetitions; treating repetitions as independent instances would otherwise
produce severely optimistic sample sizes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np

from .horizon import horizon_nonparam


@dataclass(frozen=True)
class Design:
    instances: int
    reps: int

    @property
    def runs(self) -> int:
        return self.instances * self.reps


@dataclass
class PowerResult:
    design: dict
    simulations: int
    h50_true: float
    shape_true: float
    frailty_sd: float
    median_h50: float
    median_h50_ci_width: float
    h50_coverage: float
    h50_precision_power: float
    median_score: float
    median_score_ci_width: float
    score_precision_power: float
    shape_test_power: float


def _scale_for_h50(h50: float, shape: float) -> float:
    if h50 <= 0 or shape <= 0:
        raise ValueError("h50 and shape must be positive")
    return h50 / (math.log(2.0) ** (1.0 / shape))


def simulate_prefixes(
    design: Design,
    *,
    steps: int,
    h50: float,
    shape: float,
    frailty_sd: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate (instance, rep) all-correct prefixes with right censoring."""
    if design.instances < 1 or design.reps < 1 or steps < 1:
        raise ValueError("instances, reps, and steps must be positive")
    lam = _scale_for_h50(h50, shape)
    if frailty_sd < 0:
        raise ValueError("frailty_sd must be non-negative")
    # E[frailty]=1.  One draw per instance is shared by every repetition.
    frailty = np.exp(
        rng.normal(-0.5 * frailty_sd**2, frailty_sd, size=(design.instances, 1))
    )
    u = np.clip(rng.random((design.instances, design.reps)), 1e-12, 1 - 1e-12)
    event_time = lam * ((-np.log(u) / frailty) ** (1.0 / shape))
    # Prefix is the number of successful steps before the first failed step.
    prefix = np.maximum(np.ceil(event_time).astype(int) - 1, 0)
    return np.minimum(prefix, steps)


def cluster_bootstrap(
    prefixes: np.ndarray,
    *,
    steps: int,
    draws: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap instances, retaining all repetitions within each instance."""
    if prefixes.ndim != 2:
        raise ValueError("prefixes must have shape (instances, reps)")
    n = prefixes.shape[0]
    idx = rng.integers(0, n, size=(draws, n))
    h50 = np.empty(draws, dtype=float)
    score = np.empty(draws, dtype=float)
    for i, take in enumerate(idx):
        sample = prefixes[take].reshape(-1)
        h50[i] = horizon_nonparam(sample.tolist(), steps, 0.5)
        score[i] = 100.0 * float(np.mean(sample / steps))
    return h50, score


def weibull_shape_lrt(prefixes: np.ndarray, steps: int) -> tuple[float, float]:
    """Continuous-Weibull planning approximation: return (k_hat, LR).

    Production reporting uses the discrete survival estimator.  This faster
    continuous likelihood is only for Monte-Carlo power planning and treats a
    failure after prefix x as an event at x+1; full-length runs are censored.
    """
    flat = prefixes.reshape(-1).astype(float)
    event = flat < steps
    d = int(np.sum(event))
    if d < 2:
        return float("nan"), 0.0
    time = np.where(event, flat + 1.0, float(steps))
    logt_event = np.log(time[event])

    def profile_ll(k: float) -> float:
        sum_tk = float(np.sum(time**k))
        lam = (sum_tk / d) ** (1.0 / k)
        return (
            d * math.log(k)
            - d * k * math.log(lam)
            + (k - 1.0) * float(np.sum(logt_event))
            - float(np.sum((time / lam) ** k))
        )

    grid = np.linspace(0.25, 3.0, 221)
    lls = np.asarray([profile_ll(float(k)) for k in grid])
    best = int(np.argmax(lls))
    ll0 = profile_ll(1.0)
    return float(grid[best]), max(0.0, 2.0 * (float(lls[best]) - ll0))


def evaluate_design(
    design: Design,
    *,
    steps: int,
    h50: float,
    shape: float,
    frailty_sd: float = 0.6,
    simulations: int = 200,
    bootstrap_draws: int = 300,
    max_h50_ci_width: float = 4.0,
    max_score_ci_width: float = 12.0,
    seed: int = 0,
) -> PowerResult:
    rng = np.random.default_rng(seed)
    h_est, h_width, h_cover, score_est, score_width, shape_hit = [], [], [], [], [], []
    for _ in range(simulations):
        prefixes = simulate_prefixes(
            design,
            steps=steps,
            h50=h50,
            shape=shape,
            frailty_sd=frailty_sd,
            rng=rng,
        )
        h = float(horizon_nonparam(prefixes.reshape(-1).tolist(), steps, 0.5))
        score = 100.0 * float(np.mean(prefixes / steps))
        hb, sb = cluster_bootstrap(
            prefixes, steps=steps, draws=bootstrap_draws, rng=rng
        )
        hlo, hhi = np.percentile(hb, [2.5, 97.5])
        slo, shi = np.percentile(sb, [2.5, 97.5])
        k_hat, lr = weibull_shape_lrt(prefixes, steps)
        h_est.append(h)
        h_width.append(float(hhi - hlo))
        h_cover.append(bool(hlo <= h50 <= hhi))
        score_est.append(score)
        score_width.append(float(shi - slo))
        shape_hit.append(bool(lr > 3.841 and np.isfinite(k_hat) and (k_hat - 1) * (shape - 1) > 0))
    return PowerResult(
        design=asdict(design),
        simulations=simulations,
        h50_true=h50,
        shape_true=shape,
        frailty_sd=frailty_sd,
        median_h50=float(np.median(h_est)),
        median_h50_ci_width=float(np.median(h_width)),
        h50_coverage=float(np.mean(h_cover)),
        h50_precision_power=float(np.mean(np.asarray(h_width) <= max_h50_ci_width)),
        median_score=float(np.median(score_est)),
        median_score_ci_width=float(np.median(score_width)),
        score_precision_power=float(np.mean(np.asarray(score_width) <= max_score_ci_width)),
        shape_test_power=float(np.mean(shape_hit)),
    )
