"""Confirmatory, cluster-aware survival estimates for trajectory runs.

The exploratory analyzer predates repeated runs per task instance.  This
module keeps the confirmatory estimand explicit: model failures are events,
infrastructure interruptions are right-censoring, and bootstrap resampling is
over task instances while retaining every repetition within an instance.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np


def observation(row: dict[str, Any]) -> tuple[int | None, int]:
    """Return ``(first_failure_step, observed_steps)`` for one run.

    ``None`` means no model failure was observed before the run was censored or
    completed.  A failure at step t means exactly t-1 transitions survived.
    """
    observed = len(row.get("step_ok") or [])
    first = row.get("first_dev")
    event = int(first) if first is not None and int(first) <= observed else None
    return event, observed


def discrete_survival(
    observations: list[tuple[int | None, int]], steps: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Product-limit survival for the first model error on a discrete grid.

    A run interrupted after n correct observed steps is censored after n and is
    not spuriously treated as failing at n+1.  Values beyond the final at-risk
    step are ``nan`` because the survival probability is not identified there.
    """
    if steps < 1:
        raise ValueError("steps must be positive")
    survival = np.full(steps, np.nan, dtype=float)
    at_risk = np.zeros(steps, dtype=int)
    events = np.zeros(steps, dtype=int)
    current = 1.0
    identifiable = True
    for t in range(1, steps + 1):
        risk = sum(
            observed >= t and (event is None or event >= t)
            for event, observed in observations
        )
        fail = sum(event == t and observed >= t for event, observed in observations)
        at_risk[t - 1] = risk
        events[t - 1] = fail
        if not identifiable:
            continue
        if risk == 0 and current == 0.0:
            # Once every remaining trajectory has failed, survival is known
            # to stay zero even though no run remains at risk.
            survival[t - 1] = 0.0
            continue
        if risk == 0:
            identifiable = False
            continue
        current *= 1.0 - fail / risk
        survival[t - 1] = current
    return survival, at_risk, events


def horizon_from_survival(survival: np.ndarray, threshold: float) -> int:
    if not 0 < threshold <= 1:
        raise ValueError("threshold must lie in (0, 1]")
    return max(
        (i for i, value in enumerate(survival, start=1) if np.isfinite(value) and value >= threshold),
        default=0,
    )


def survival_metrics(
    observations: list[tuple[int | None, int]], steps: int
) -> dict[str, Any]:
    survival, at_risk, events = discrete_survival(observations, steps)
    fully_identified = bool(np.all(np.isfinite(survival)))
    return {
        "h50": horizon_from_survival(survival, 0.5),
        "h90": horizon_from_survival(survival, 0.9),
        "complete_probability": float(survival[-1]) if fully_identified else float("nan"),
        # Sum_s P(prefix >= s) is E[prefix] for a fully observed horizon.
        "normalized_prefix_score": (
            100.0 * float(np.sum(survival)) / steps if fully_identified else float("nan")
        ),
        "survival": survival.tolist(),
        "at_risk": at_risk.tolist(),
        "events": events.tolist(),
    }


def _percentile(values: list[float], q: float) -> float:
    finite = [value for value in values if np.isfinite(value)]
    return float(np.percentile(finite, q)) if finite else float("nan")


def cluster_bootstrap_metrics(
    rows: list[dict[str, Any]],
    *,
    steps: int,
    draws: int = 2000,
    seed: int = 0,
) -> dict[str, list[float]]:
    """Resample instance clusters, preserving every repetition in a cluster."""
    if draws < 1:
        raise ValueError("draws must be positive")
    clusters: dict[str, list[tuple[int | None, int]]] = defaultdict(list)
    for row in rows:
        if not row.get("instance_id"):
            raise ValueError("cluster bootstrap requires instance_id on every row")
        clusters[str(row["instance_id"])].append(observation(row))
    ids = sorted(clusters)
    if not ids:
        raise ValueError("cluster bootstrap requires at least one observed instance")
    rng = np.random.default_rng(seed)
    out = {"h50": [], "h90": [], "complete_probability": [], "normalized_prefix_score": []}
    for _ in range(draws):
        sampled = rng.choice(ids, size=len(ids), replace=True)
        obs = [item for instance_id in sampled for item in clusters[str(instance_id)]]
        metrics = survival_metrics(obs, steps)
        for key in out:
            out[key].append(float(metrics[key]))
    return out


def confidence_intervals(samples: dict[str, list[float]]) -> dict[str, list[float]]:
    return {
        key: [_percentile(values, 2.5), _percentile(values, 97.5)]
        for key, values in samples.items()
    }
