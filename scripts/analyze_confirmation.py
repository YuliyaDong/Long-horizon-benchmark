#!/usr/bin/env python3
"""Analyze preregistered trajectory confirmations with instance clustering.

Example for the frozen GPT-5.6 confirmation (10,000 bootstrap draws)::

    python3 scripts/analyze_confirmation.py \
      --results 'results/experiments/BATCH/raw/*.jsonl' \
      --out results/experiments/BATCH/confirmation-report.md
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.analysis.compat import assert_compatible_groups
from eval.analysis.confirmation import (
    cluster_bootstrap_metrics,
    confidence_intervals,
    survival_metrics,
)
from scripts.summarize_trajectories import error_kind


def _fmt(value: float, digits: int = 1) -> str:
    return "-" if value != value else f"{value:.{digits}f}"


def _ratio(numerator: int | float, denominator: int | float) -> float:
    return float(numerator) / float(denominator) if denominator else float("nan")


def trajectory_diagnostics(rows: list[dict], *, steps: int, point: dict) -> dict:
    """Return descriptive diagnostics without changing the survival estimand.

    ``step_exact`` is the marginal exact rate among rows observed at each
    position.  ``recovery`` describes later exact states after the first
    deviation; it is deliberately not called error correction because a
    history-conditioned model may arrive back at the oracle state by chance.
    Request wall time is cumulative provider latency and is not batch elapsed
    time when shards run concurrently.
    """
    first = Counter(
        int(row["first_dev"])
        for row in rows
        if row.get("first_dev") is not None
    )
    parse = Counter(
        int(position)
        for row in rows
        for position in set(row.get("parse_fail") or [])
    )

    step_exact = []
    for position in range(1, steps + 1):
        observed = [
            bool(row["step_ok"][position - 1])
            for row in rows
            if len(row.get("step_ok") or []) >= position
        ]
        step_exact.append(
            {
                "position": position,
                "observed": len(observed),
                "correct": sum(observed),
                "rate": _ratio(sum(observed), len(observed)),
            }
        )

    deviated = [row for row in rows if row.get("first_dev") is not None]
    recovered_steps = 0
    post_deviation_steps = 0
    rows_with_recovery = 0
    for row in deviated:
        first_dev = int(row["first_dev"])
        later = [bool(value) for value in (row.get("step_ok") or [])[first_dev:]]
        recovered_steps += sum(later)
        post_deviation_steps += len(later)
        rows_with_recovery += bool(any(later))

    usage_keys = ("calls", "prompt_tok", "completion_tok", "reasoning_tok", "wall_ms")
    totals = {
        key: sum(float((row.get("usage") or {}).get(key, 0) or 0) for row in rows)
        for key in usage_keys
    }
    # Counts and token fields are integral in every supported provider.  Keep
    # wall_ms as a float while avoiding noisy ``7200.0`` values in JSON.
    for key in usage_keys[:-1]:
        totals[key] = int(totals[key])
    observed_steps = sum(len(row.get("step_ok") or []) for row in rows)
    model_output_tokens = int(totals["completion_tok"] + totals["reasoning_tok"])

    at_risk = point["at_risk"]
    events = point["events"]
    return {
        "hazard": [
            _ratio(event, risk) for event, risk in zip(events, at_risk)
        ],
        "first_deviation": {
            "counts_by_position": {
                str(position): first.get(position, 0)
                for position in range(1, steps + 1)
            },
            "no_deviation_rows": len(rows) - sum(first.values()),
            "median_among_deviated": (
                float(median(list(first.elements()))) if first else float("nan")
            ),
        },
        "recovery": {
            "deviated_rows": len(deviated),
            "rows_with_later_exact_state": rows_with_recovery,
            "row_rate": _ratio(rows_with_recovery, len(deviated)),
            "later_exact_steps": recovered_steps,
            "post_deviation_observed_steps": post_deviation_steps,
            "step_rate": _ratio(recovered_steps, post_deviation_steps),
        },
        "step_exact": step_exact,
        "parse_failures": {
            "steps": sum(parse.values()),
            "rows": sum(bool(row.get("parse_fail")) for row in rows),
            "counts_by_position": {
                str(position): parse.get(position, 0)
                for position in range(1, steps + 1)
            },
        },
        "usage": {
            "totals": totals,
            "observed_steps": observed_steps,
            "model_output_tokens": model_output_tokens,
            "model_output_tokens_per_observed_step": _ratio(
                model_output_tokens, observed_steps
            ),
            "prompt_tokens_per_observed_step": _ratio(
                totals["prompt_tok"], observed_steps
            ),
            "request_wall_ms_per_call": _ratio(totals["wall_ms"], totals["calls"]),
            "cumulative_request_wall_hours": totals["wall_ms"] / 3_600_000.0,
        },
    }


def summarize(rows: list[dict], *, draws: int, seed: int) -> dict:
    steps_values = {int(row.get("steps", 0)) for row in rows}
    if len(steps_values) != 1 or 0 in steps_values:
        raise ValueError(f"confirmation group must have one positive steps value, got {steps_values}")
    steps = next(iter(steps_values))

    filtered = [row for row in rows if row.get("completion_status") == "filtered"]
    budget = [row for row in rows if row.get("completion_status") == "budget_exhausted"]
    # Filters and budget exhaustion are required diagnostics, not model-error
    # events.  Infrastructure interruptions with observed steps enter as
    # right-censored runs; zero-observation rows carry no survival information.
    eligible = [
        row for row in rows
        if row not in filtered and row not in budget and len(row.get("step_ok") or []) > 0
    ]
    if not eligible:
        raise ValueError("no eligible observed trajectory runs")
    point = survival_metrics(
        [
            (
                int(row["first_dev"]) if row.get("first_dev") is not None else None,
                len(row.get("step_ok") or []),
            )
            for row in eligible
        ],
        steps,
    )
    samples = cluster_bootstrap_metrics(eligible, steps=steps, draws=draws, seed=seed)
    instances = {str(row["instance_id"]) for row in eligible}
    reps = Counter(str(row["instance_id"]) for row in eligible)
    report = {
        **point,
        "ci": confidence_intervals(samples),
        "steps": steps,
        "planned_rows": len(rows),
        "eligible_rows": len(eligible),
        "instances": len(instances),
        "reps_min": min(reps.values()),
        "reps_max": max(reps.values()),
        "complete_rows": sum(
            row.get("completion_status") == "complete" and len(row.get("step_ok") or []) == steps
            for row in eligible
        ),
        "parse_failure_steps": sum(len(set(row.get("parse_fail") or [])) for row in eligible),
        "budget_exhausted_rows": len(budget),
        "filtered_rows": len(filtered),
        "infra_errors": dict(
            Counter(error_kind(str(row.get("error"))) for row in rows if row.get("error"))
        ),
    }
    report["diagnostics"] = trajectory_diagnostics(eligible, steps=steps, point=point)
    return report


def _series(values: list[float], *, digits: int = 3) -> str:
    return ", ".join(
        f"{position}:{_fmt(value, digits)}"
        for position, value in enumerate(values, start=1)
    )


def _nonzero_positions(counts: dict[str, int]) -> str:
    shown = [f"{position}:{count}" for position, count in counts.items() if count]
    return ", ".join(shown) if shown else "none"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True, help="JSONL paths or globs")
    ap.add_argument("--out", default=None)
    ap.add_argument("--bootstrap-draws", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = []
    for pattern in args.results:
        for filename in sorted(glob.glob(pattern)):
            rows.extend(
                json.loads(line)
                for line in Path(filename).read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
    assert_compatible_groups(rows)
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        key = (
            row.get("model"), row.get("category") or row.get("domain"),
            row.get("cell"), row.get("arm"), row.get("config_id"),
            row.get("difficulty_spec_id"), row.get("eval_commit"),
        )
        groups[key].append(row)

    reports = []
    ordered = sorted(
        groups.items(), key=lambda item: tuple("" if value is None else str(value) for value in item[0])
    )
    for i, (key, part) in enumerate(ordered):
        report = summarize(part, draws=args.bootstrap_draws, seed=args.seed + i)
        report["bootstrap_draws"] = args.bootstrap_draws
        report["bootstrap_seed"] = args.seed + i
        report.update(dict(zip(
            ("model", "domain", "cell", "arm", "config_id", "difficulty_spec_id", "eval_commit"),
            key,
        )))
        reports.append(report)

    lines = [
        "# LHEF confirmatory clustered survival report", "",
        "Intervals resample task instances and retain all repetitions; infrastructure interruptions are right-censored.", "",
        "| model | domain/cell | instances × reps | eligible/rows | H@50 [95% CI] | H@90 [95% CI] | P(exact all steps) [95% CI] | prefix score [95% CI] | parse steps | filtered | budget |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for report in reports:
        ci = report["ci"]
        reps = (
            str(report["reps_min"]) if report["reps_min"] == report["reps_max"]
            else f"{report['reps_min']}–{report['reps_max']}"
        )
        lines.append(
            f"| {report['model']} | {report['domain']}/{report['cell']} | "
            f"{report['instances']} × {reps} | {report['eligible_rows']}/{report['planned_rows']} | "
            f"{report['h50']} [{_fmt(ci['h50'][0], 0)}, {_fmt(ci['h50'][1], 0)}] | "
            f"{report['h90']} [{_fmt(ci['h90'][0], 0)}, {_fmt(ci['h90'][1], 0)}] | "
            f"{_fmt(report['complete_probability'], 3)} "
            f"[{_fmt(ci['complete_probability'][0], 3)}, {_fmt(ci['complete_probability'][1], 3)}] | "
            f"{_fmt(report['normalized_prefix_score'])} "
            f"[{_fmt(ci['normalized_prefix_score'][0])}, {_fmt(ci['normalized_prefix_score'][1])}] | "
            f"{report['parse_failure_steps']} | {report['filtered_rows']} | "
            f"{report['budget_exhausted_rows']} |"
        )
    lines += [
        "",
        "## Per-step diagnostics",
        "",
        "Step exact is marginal among observed rows. Recovery means a later exact oracle state "
        "after first deviation, not necessarily active error correction. Request wall time is "
        "summed provider latency, not concurrent batch elapsed time.",
    ]
    for report in reports:
        diag = report["diagnostics"]
        first = diag["first_deviation"]
        recovery = diag["recovery"]
        usage = diag["usage"]
        totals = usage["totals"]
        lines += [
            "",
            f"### {report['model']} / {report['domain']}/{report['cell']}",
            "",
            f"- First deviation counts: {_nonzero_positions(first['counts_by_position'])}; "
            f"none: {first['no_deviation_rows']}.",
            f"- Later exact-state recovery: {recovery['rows_with_later_exact_state']}/"
            f"{recovery['deviated_rows']} deviated runs ({_fmt(100 * recovery['row_rate'])}%); "
            f"{recovery['later_exact_steps']}/{recovery['post_deviation_observed_steps']} later "
            f"steps ({_fmt(100 * recovery['step_rate'])}%).",
            f"- Parse-failure positions: "
            f"{_nonzero_positions(diag['parse_failures']['counts_by_position'])} "
            f"({diag['parse_failures']['steps']} steps in {diag['parse_failures']['rows']} runs).",
            f"- Usage: {totals['calls']} calls; prompt={totals['prompt_tok']:,}, "
            f"visible output={totals['completion_tok']:,}, reasoning={totals['reasoning_tok']:,} "
            f"tokens; output+reasoning/step={usage['model_output_tokens_per_observed_step']:.1f}; "
            f"cumulative request latency={usage['cumulative_request_wall_hours']:.2f} h.",
            f"- Hazard by step: {_series(diag['hazard'])}.",
            f"- Marginal step exact: "
            + _series([row['rate'] for row in diag['step_exact']]),
        ]
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        out.with_suffix(".json").write_text(
            json.dumps(reports, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
