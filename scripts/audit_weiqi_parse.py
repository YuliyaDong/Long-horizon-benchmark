#!/usr/bin/env python3
"""Reproduce the Weiqi parse-failure taxonomy and narrow ko-format audit.

The primary confirmatory result remains frozen.  This script only asks how
the result would change if the evaluator accepted the model's common
``ko: (r,c)`` spelling in addition to the preregistered ``ko: r,c`` spelling.
It does not repair incomplete boards, illegal symbols, or semantic errors.

Example::

    python3 scripts/audit_weiqi_parse.py \
      --results 'results/experiments/BATCH/raw/*.jsonl' \
      --transcripts results/transcripts/BATCH \
      --out-dir results/experiments/BATCH
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.analysis.compat import assert_compatible_groups
from eval.analysis.confirmation import (
    cluster_bootstrap_metrics,
    confidence_intervals,
    survival_metrics,
)
from eval.grading.channels import extract_state, grade_state
from task_generator.core.interfaces import RuleSpec
from task_generator.weiqi import GoSystem


FROZEN_PARSER_CONTRACT = "weiqi-state-v1"
CURRENT_PARSER_CONTRACT = "weiqi-state-v2"
PAREN_KO = re.compile(r"(ko\s*:\s*)\((\d+)\s*,\s*(\d+)\)", re.IGNORECASE)
TURN = re.compile(r"to move\s*:\s*(black|white|game over|\(x\)|\(o\))", re.IGNORECASE)
CAPTURES = re.compile(r"black\s*=\s*(-?\d+)\s+white\s*=\s*(-?\d+)", re.IGNORECASE)
STRICT_KO = re.compile(r"ko\s*:\s*(none|(\d+)\s*,\s*(\d+))", re.IGNORECASE)


class FrozenGoSystemV1(GoSystem):
    """The exact parser used by the frozen confirmation evaluator.

    This intentionally duplicates the old implementation.  Historical raw
    grades must not change when :class:`GoSystem` gains a more compatible
    parser for future batches.
    """

    state_parser_version = "1"

    def parse_state(self, text: str, notation: str = "default") -> dict | None:
        ch = {".": 0, "X": 1, "O": 2}
        rows, turn, cap, ko = [], None, None, "missing"
        for line in text.strip().splitlines():
            stripped = line.strip()
            if stripped and set(stripped) <= set(".XO"):
                rows.append([ch[value] for value in stripped])
                continue
            low = stripped.lower()
            if "to move" in low:
                match = re.search(
                    r"to move\s*:\s*(black|white|game over|\(x\)|\(o\))", low
                )
                turn = None
                if match:
                    token = match.group(1)
                    turn = (
                        1 if token in ("black", "(x)")
                        else 2 if token in ("white", "(o)")
                        else 0
                    )
                captures = re.search(
                    r"black\s*=\s*(-?\d+)\s+white\s*=\s*(-?\d+)", low
                )
                if captures:
                    cap = [int(captures.group(1)), int(captures.group(2))]
                strict_ko = re.search(
                    r"ko\s*:\s*(none|(\d+)\s*,\s*(\d+))", low
                )
                if strict_ko:
                    ko = (
                        None
                        if strict_ko.group(1) == "none"
                        else [int(strict_ko.group(2)) - 1, int(strict_ko.group(3)) - 1]
                    )
        if len(rows) != self.n or any(len(row) != self.n for row in rows):
            return None
        if turn is None or cap is None or ko == "missing":
            return None
        return {"b": rows, "turn": turn, "ko": ko, "cap": cap}


def normalize_parenthesized_ko(reply: str) -> tuple[str, bool]:
    normalized, count = PAREN_KO.subn(r"\1\2,\3", reply)
    return normalized, bool(count)


def classify_parse_failure(reply: str, board_size: int) -> tuple[str, dict[str, Any]]:
    """Classify one reply using the same lexical constraints as GoSystem."""
    lines = extract_state(reply).splitlines()
    board = [line.strip() for line in lines if line.strip() and set(line.strip()) <= set(".XO")]
    metadata = [line.strip() for line in lines if "to move" in line.lower()]
    board_ids = {i for i, line in enumerate(lines) if line.strip() in board}
    metadata_ids = {i for i, line in enumerate(lines) if "to move" in line.lower()}
    extra = [
        line.strip() for i, line in enumerate(lines)
        if line.strip() and i not in board_ids and i not in metadata_ids
    ]
    detail = {
        "line_count": len(lines),
        "board_rows": len(board),
        "widths": [len(line) for line in board],
        "metadata": metadata,
        "extra": extra,
    }
    if len(board) != board_size:
        return "board_row_count", detail
    if any(len(line) != board_size for line in board):
        return "board_row_width", detail
    if not metadata:
        return "metadata_missing", detail
    meta = metadata[-1]
    if TURN.search(meta) is None:
        return "metadata_malformed:turn", detail
    if CAPTURES.search(meta) is None:
        return "metadata_malformed:captures", detail
    if STRICT_KO.search(meta) is None:
        return "metadata_malformed:ko", detail
    return "unclassified", detail


def transcript_name(row: dict) -> str:
    short = str(row["instance_id"]).split("/")[-1]
    domain = str(row.get("category") or row.get("domain"))
    # 带 `served_models` 的行来自 2026-10-29 之后的 runner，文件名里多了模型名
    # （否则同批多个模型跑同一实例会互相覆盖）。老批次仍按旧名读。
    if "served_models" in row and row.get("model"):
        mtag = str(row["model"]).replace("/", "_")
        return f"{domain}-{short}-{mtag}-{row['arm']}-rep{int(row['rep'])}.jsonl"
    return f"{domain}-{short}-{row['arm']}-rep{int(row['rep'])}.jsonl"


def load_transcript(row: dict, root: Path) -> list[dict]:
    path = root / transcript_name(row)
    if not path.is_file():
        raise FileNotFoundError(f"missing transcript for {row.get('run_key')}: {path}")
    steps = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    expected = list(range(1, len(row.get("step_ok") or []) + 1))
    observed = [int(item.get("t", 0)) for item in steps]
    if observed != expected:
        raise ValueError(f"transcript positions do not match raw row {row.get('run_key')}")
    if [bool(item.get("ok")) for item in steps] != [bool(x) for x in row["step_ok"]]:
        raise ValueError(f"transcript grades do not match raw row {row.get('run_key')}")
    return steps


def verify_transcript_set(rows: list[dict], root: Path) -> dict[str, list[dict]]:
    """Fail closed unless the batch has exactly one matching transcript/run."""
    expected = [transcript_name(row) for row in rows]
    if len(expected) != len(set(expected)):
        duplicates = sorted(name for name, count in Counter(expected).items() if count > 1)
        raise ValueError(f"raw rows map to duplicate transcript names: {duplicates[:3]}")
    actual = {path.name for path in root.glob("*.jsonl") if path.is_file()}
    missing = sorted(set(expected) - actual)
    extra = sorted(actual - set(expected))
    if missing or extra:
        raise ValueError(
            f"transcript set mismatch: missing={missing[:3]}, extra={extra[:3]}"
        )
    return {
        str(row.get("run_key") or name): load_transcript(row, root)
        for row, name in zip(rows, expected)
    }


def system_for(row: dict, parser_contract: str = FROZEN_PARSER_CONTRACT) -> GoSystem:
    spec = row.get("difficulty_spec") or {}
    try:
        n = int(spec["extra"]["n"])
        rule = RuleSpec(**spec["rule"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("weiqi audit requires difficulty_spec.extra.n and rule") from exc
    if parser_contract == FROZEN_PARSER_CONTRACT:
        return FrozenGoSystemV1(n, rule)
    if parser_contract == CURRENT_PARSER_CONTRACT:
        return GoSystem(n, rule)
    raise ValueError(f"unsupported Weiqi parser contract: {parser_contract}")


def audit(
    rows: list[dict],
    transcript_root: Path,
    *,
    draws: int = 10000,
    seed: int = 1,
) -> tuple[dict, dict]:
    transcripts = verify_transcript_set(rows, transcript_root)
    weiqi = [
        row for row in rows
        if (row.get("category") or row.get("domain")) == "weiqi"
    ]
    if not weiqi:
        raise ValueError("no weiqi rows found")
    assert_compatible_groups(weiqi)
    input_contracts = {
        row.get("parser_contract")
        or (row.get("config") or {}).get("parser_contract")
        for row in weiqi
    }
    if not input_contracts <= {None, FROZEN_PARSER_CONTRACT}:
        raise ValueError(
            "frozen Weiqi audit only accepts legacy/v1 results, got "
            f"{sorted(str(value) for value in input_contracts)}"
        )
    steps_values = {int(row.get("steps", 0)) for row in weiqi}
    if len(steps_values) != 1 or 0 in steps_values:
        raise ValueError(f"weiqi rows must share one positive horizon, got {steps_values}")
    steps = next(iter(steps_values))

    counts: Counter[str] = Counter()
    details = []
    adjusted = []
    changed = []
    parenthesized_steps = 0
    semantic_correct = 0
    still_unparseable = 0

    for row in weiqi:
        transcript = transcripts[str(row.get("run_key") or transcript_name(row))]
        system = system_for(row, FROZEN_PARSER_CONTRACT)
        sensitivity_system = system_for(row, CURRENT_PARSER_CONTRACT)
        updated = deepcopy(row)
        updated["step_ok"] = list(updated.get("step_ok") or [])
        remaining_parse = []
        for position in sorted(set(row.get("parse_fail") or [])):
            step = transcript[position - 1]
            reply = str(step.get("reply") or "")
            truth = system.parse_state(extract_state(str(step.get("truth") or "")))
            if truth is None:
                raise ValueError(f"canonical truth is unparseable at {row.get('run_key')} step {position}")
            primary_ok, primary_info = grade_state(reply, system, truth)
            if primary_ok or not primary_info.get("parse_fail"):
                raise ValueError(
                    f"raw parse_fail disagrees with frozen parser at {row.get('run_key')} step {position}"
                )

            kind, detail = classify_parse_failure(reply, system.n)
            counts[kind] += 1
            details.append(
                {
                    "instance_id": row["instance_id"],
                    "rep": int(row["rep"]),
                    "t": position,
                    "first_dev": row.get("first_dev"),
                    "kind": kind,
                    **detail,
                    "reply": reply,
                }
            )

            _normalized, did_normalize = normalize_parenthesized_ko(reply)
            if not did_normalize:
                remaining_parse.append(position)
                continue
            parenthesized_steps += 1
            ok, info = grade_state(reply, sensitivity_system, truth)
            semantic_correct += int(ok)
            still_unparseable += int(bool(info.get("parse_fail")))
            if info.get("parse_fail"):
                remaining_parse.append(position)
            updated["step_ok"][position - 1] = bool(ok)
            changed.append(
                {
                    "instance_id": row["instance_id"],
                    "rep": int(row["rep"]),
                    "t": position,
                    "semantic_ok": bool(ok),
                    "first_dev_primary": row.get("first_dev"),
                }
            )

        updated["first_dev"] = next(
            (position for position, ok in enumerate(updated["step_ok"], start=1) if not ok),
            None,
        )
        updated["parse_fail"] = remaining_parse
        adjusted.append(updated)

    point = survival_metrics(
        [
            (
                int(row["first_dev"]) if row.get("first_dev") is not None else None,
                len(row.get("step_ok") or []),
            )
            for row in adjusted
        ],
        steps,
    )
    samples = cluster_bootstrap_metrics(adjusted, steps=steps, draws=draws, seed=seed)

    common = {
        "schema_version": 1,
        "batch_id": next(iter({row.get("batch_id") for row in weiqi})),
        "eval_commit": next(iter({row.get("eval_commit") for row in weiqi})),
        "config_id": next(iter({row.get("config_id") for row in weiqi})),
        "difficulty_spec_id": next(iter({row.get("difficulty_spec_id") for row in weiqi})),
        "primary_parser_contract": FROZEN_PARSER_CONTRACT,
        "rows": len(weiqi),
        "transcripts_verified": len(weiqi),
        "batch_rows": len(rows),
        "batch_transcripts_verified": len(transcripts),
    }
    parse_report = {
        **common,
        "counts": dict(sorted(counts.items())),
        "steps": sum(counts.values()),
        "runs": sum(bool(row.get("parse_fail")) for row in weiqi),
        "details": details,
    }
    sensitivity = {
        **common,
        "audit_only_not_primary": True,
        "sensitivity_parser_contract": CURRENT_PARSER_CONTRACT,
        "normalization": "ko: (r,c) -> ko: r,c",
        "parenthesized_steps": parenthesized_steps,
        "semantic_correct": semantic_correct,
        "semantic_wrong": parenthesized_steps - semantic_correct,
        "still_unparseable": still_unparseable,
        "point": point,
        "ci": confidence_intervals(samples),
        "bootstrap_draws": draws,
        "bootstrap_seed": seed,
        "remaining_parse_steps": sum(len(row["parse_fail"]) for row in adjusted),
        "changed": changed,
    }
    return parse_report, sensitivity


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True, help="raw JSONL paths or globs")
    ap.add_argument("--transcripts", required=True, help="batch transcript directory")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--bootstrap-draws", type=int, default=10000)
    ap.add_argument("--bootstrap-seed", type=int, default=1)
    args = ap.parse_args()

    rows = []
    for pattern in args.results:
        for filename in sorted(glob.glob(pattern)):
            rows.extend(
                json.loads(line)
                for line in Path(filename).read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
    parse_report, sensitivity = audit(
        rows,
        Path(args.transcripts),
        draws=args.bootstrap_draws,
        seed=args.bootstrap_seed,
    )
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "parse-audit.json").write_text(
        json.dumps(parse_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out / "ko-format-sensitivity.json").write_text(
        json.dumps(sensitivity, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"weiqi parse audit: {parse_report['steps']} steps / {parse_report['runs']} runs; "
        f"parenthesized ko {sensitivity['parenthesized_steps']}, "
        f"semantic correct {sensitivity['semantic_correct']}"
    )


if __name__ == "__main__":
    main()
