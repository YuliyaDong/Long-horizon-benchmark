#!/usr/bin/env python3
"""Summarize full-history calibration trajectories.

The calibration score is the normalized exact all-correct prefix:
``100 * mean(prefix / observed horizon)``. It says how much of the requested
trajectory the model maintains without a single state error. H@50/H@90 and
all-complete rate remain separate outputs; the score is only a convenient
difficulty-selection statistic.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.analysis.horizon import horizon_nonparam
from eval.analysis.compat import assert_compatible_groups


def error_kind(text: str) -> str:
    low = text.lower()
    if "content_filter" in low or "content management policy" in low:
        return "content_filter"
    for code in ("429", "408", "500", "502", "503", "504", "529"):
        if f"http {code}" in low or f"status={code}" in low:
            return "http_" + code
    if "timeout" in low:
        return "timeout"
    return "other"


def summarize_group(key: tuple, part: list[dict]) -> dict:
    """Summarize one configuration while quarantining interrupted runs.

    A partial trajectory is right-censored evidence, not a shorter successful
    trajectory.  It remains visible in ``infra_errors``/``observed_runs`` but
    must not enter the normalized-prefix score or nonparametric horizons.
    """
    observed = [r for r in part if r.get("step_ok")]
    scored = [
        r
        for r in part
        if not r.get("error")
        and isinstance(r.get("step_ok"), list)
        and len(r["step_ok"]) == int(r.get("steps", 0))
    ]
    prefixes = [
        (r["first_dev"] - 1) if r.get("first_dev") is not None else len(r["step_ok"])
        for r in scored
    ]
    horizons = [len(r["step_ok"]) for r in scored]
    score = (
        100 * float(np.mean([p / max(1, n) for p, n in zip(prefixes, horizons)]))
        if scored
        else float("nan")
    )
    max_steps = max((int(r.get("steps", 0)) for r in scored), default=0)
    errors = Counter(error_kind(str(r.get("error"))) for r in part if r.get("error"))
    return {
        "domain": key[0], "cell": key[1], "model": key[2], "arm": key[3],
        "runs": len(part), "observed_runs": len(observed), "scored_runs": len(scored),
        "complete_runs": len(scored),
        "all_correct_runs": sum(r.get("first_dev") is None for r in scored),
        "prefixes": prefixes, "score": score,
        "h50_np": horizon_nonparam(prefixes, max_steps, 0.5) if prefixes else None,
        "h90_np": horizon_nonparam(prefixes, max_steps, 0.9) if prefixes else None,
        "parse_fail_steps": sum(len(set(r.get("parse_fail") or [])) for r in scored),
        "infra_errors": dict(errors),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = []
    for pat in args.results:
        for filename in sorted(glob.glob(pat)):
            for line in Path(filename).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    row["_file"] = filename
                    rows.append(row)

    groups: dict[tuple, list[dict]] = defaultdict(list)
    assert_compatible_groups(rows)
    for row in rows:
        groups[(row.get("category"), row.get("cell"), row.get("model"), row.get("arm"))].append(row)

    reports = []
    for key, part in sorted(groups.items()):
        reports.append(summarize_group(key, part))

    lines = [
        "# GPT-5.6 full-history calibration", "",
        "Score = mean exact all-correct prefix / observed horizon × 100.", "",
        "| domain | cell | runs | complete | all-correct | prefixes | score | H@50 np | H@90 np | parse steps | infra |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    for r in reports:
        infra = ", ".join(f"{k}:{v}" for k, v in sorted(r["infra_errors"].items())) or "-"
        lines.append(
            f"| {r['domain']} | {r['cell']} | {r['runs']} | {r['complete_runs']} | "
            f"{r['all_correct_runs']} | {r['prefixes']} | {r['score']:.1f} | "
            f"{r['h50_np']} | {r['h90_np']} | {r['parse_fail_steps']} | {infra} |"
        )
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        out.with_suffix(".json").write_text(json.dumps(reports, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
