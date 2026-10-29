#!/usr/bin/env python3
"""Monte-Carlo power table for clustered execution-horizon designs."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.analysis.power import Design, evaluate_design


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--h50", type=float, required=True)
    ap.add_argument("--shape", type=float, required=True)
    ap.add_argument("--frailty-sd", type=float, default=0.6)
    ap.add_argument("--designs", default="6x3,12x3,20x3,30x5",
                    help="comma-separated instances x reps")
    ap.add_argument("--simulations", type=int, default=200)
    ap.add_argument("--bootstrap-draws", type=int, default=300)
    ap.add_argument("--max-h50-ci-width", type=float, default=4.0)
    ap.add_argument("--max-score-ci-width", type=float, default=12.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    designs = []
    for text in args.designs.split(","):
        left, right = text.lower().split("x", 1)
        designs.append(Design(int(left), int(right)))
    results = [
        evaluate_design(
            design,
            steps=args.steps,
            h50=args.h50,
            shape=args.shape,
            frailty_sd=args.frailty_sd,
            simulations=args.simulations,
            bootstrap_draws=args.bootstrap_draws,
            max_h50_ci_width=args.max_h50_ci_width,
            max_score_ci_width=args.max_score_ci_width,
            seed=args.seed + i,
        )
        for i, design in enumerate(designs)
    ]
    lines = [
        "# LHEF clustered power simulation", "",
        f"steps={args.steps}, true H@50={args.h50}, Weibull k={args.shape}, "
        f"instance frailty SD={args.frailty_sd}.", "",
        "| instances | reps | runs | median H50 | H50 CI width | H50 precision power | H50 coverage | median score | score CI width | score precision power | shape-test power |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        d = result.design
        lines.append(
            f"| {d['instances']} | {d['reps']} | {d['instances']*d['reps']} | "
            f"{result.median_h50:.1f} | {result.median_h50_ci_width:.1f} | "
            f"{result.h50_precision_power:.2f} | {result.h50_coverage:.2f} | "
            f"{result.median_score:.1f} | {result.median_score_ci_width:.1f} | "
            f"{result.score_precision_power:.2f} | {result.shape_test_power:.2f} |"
        )
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        out.with_suffix(".json").write_text(
            json.dumps([asdict(result) for result in results], indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
