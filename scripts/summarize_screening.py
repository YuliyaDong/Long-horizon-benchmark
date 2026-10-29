#!/usr/bin/env python3
"""Summarize fresh-context difficulty-screening JSONL files.

The headline ``score`` is exact-state accuracy over completed model calls. API
errors and content-filter blocks are reported separately and never lower the
model score. This script is intentionally descriptive; screening batches are
too small for confirmatory claims.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from collections import Counter
from pathlib import Path


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True, help="JSONL paths or globs")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    paths: list[Path] = []
    for pattern in args.results:
        paths.extend(Path(x) for x in sorted(glob.glob(pattern)))

    reports = []
    for path in paths:
        rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        valid = [r for r in rows if not r.get("error")]
        k, n = sum(bool(r.get("ok")) for r in valid), len(valid)
        lo, hi = wilson(k, n)
        errors = Counter(error_kind(str(r.get("error"))) for r in rows if r.get("error"))
        score = 100 * k / n if n else float("nan")
        if n < 24:
            band = "insufficient"
        elif score < 65:
            band = "too_hard"
        elif score <= 90:
            # A one-step p around 0.8--0.9 predicts a normalized reliable
            # prefix around 15--35% over 24 steps, the desired hist range.
            band = "hist_candidate"
        else:
            band = "too_easy"
        usage = [
            int(r.get("usage", {}).get("completion_tok", 0))
            + int(r.get("usage", {}).get("reasoning_tok", 0))
            for r in valid
        ]
        reports.append(
            {
                "file": str(path),
                "domain": rows[0].get("domain") if rows else None,
                "cell": rows[0].get("cell") if rows else None,
                "config_id": rows[0].get("config_id") if rows else None,
                "rows": len(rows),
                "valid": n,
                "correct": k,
                "score": score,
                "score_ci": [100 * lo, 100 * hi],
                "band": band,
                "parse_failures": sum(bool(r.get("parse_fail")) for r in valid),
                "infra_errors": dict(errors),
                "mean_output_reasoning_tokens": sum(usage) / len(usage) if usage else 0.0,
            }
        )

    lines = [
        "# GPT-5.6 difficulty screening",
        "",
        "Score = exact-state accuracy over completed calls × 100; infrastructure errors are excluded.",
        "",
        "| domain | cell | valid | score | 95% CI | parse | infra | band | mean out+reasoning tok |",
        "|---|---|---:|---:|---:|---:|---|---|---:|",
    ]
    for r in reports:
        infra = ", ".join(f"{k}:{v}" for k, v in sorted(r["infra_errors"].items())) or "-"
        ci = r["score_ci"]
        lines.append(
            f"| {r['domain']} | {r['cell']} | {r['valid']} | {r['score']:.1f} | "
            f"[{ci[0]:.1f}, {ci[1]:.1f}] | {r['parse_failures']} | {infra} | "
            f"{r['band']} | {r['mean_output_reasoning_tokens']:.0f} |"
        )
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
