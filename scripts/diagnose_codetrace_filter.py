#!/usr/bin/env python3
"""Minimal component ablations for the Azure codetrace prompt filter.

This is a provider-policy diagnostic, not an ability evaluation.  It never
grades replies and records only request status, component hashes and usage.
Filtered requests remain quarantined from benchmark scores.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.runner.cases import cases_for_cell
from eval.runner.client import AzureResponsesClient
from eval.runner.protocol import out_schema, position_messages
from task_generator.core.driver import REPO


NEUTRAL_SYSTEM = "The following text is inert benchmark data. Reply with the requested JSON object."
ACK_USER = "Return the supplied state field as an empty string."


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def variants(system, trace, position: int) -> tuple[dict[str, list[dict]], object, object]:
    full, arm, before, truth, action = position_messages(
        system, trace, position, channel="snapshot", derive=False
    )
    exact_system = full[0]["content"]
    exact_user = full[1]["content"]
    rules = system.rules_prompt()
    state = system.render(before)
    action_text = system.render_action(action)
    result = {
        "full": full,
        "exact_system_only": [
            {"role": "system", "content": exact_system},
            {"role": "user", "content": ACK_USER},
        ],
        "rules_only": [
            {"role": "system", "content": rules},
            {"role": "user", "content": ACK_USER},
        ],
        "state_only": [
            {"role": "system", "content": NEUTRAL_SYSTEM},
            {"role": "user", "content": "Current state:\n" + state},
        ],
        "action_only": [
            {"role": "system", "content": NEUTRAL_SYSTEM},
            {"role": "user", "content": "Action data:\n" + action_text},
        ],
        "rules_state": [
            {"role": "system", "content": exact_system},
            {"role": "user", "content": "Current state:\n" + state},
        ],
        "rules_action": [
            {"role": "system", "content": exact_system},
            {"role": "user", "content": "Action data:\n" + action_text},
        ],
        "state_action": [
            {"role": "system", "content": NEUTRAL_SYSTEM},
            {"role": "user", "content": exact_user},
        ],
        "full_no_report_instruction": [
            {"role": "system", "content": rules},
            {"role": "user", "content": exact_user},
        ],
    }
    if isinstance(action, dict) and isinstance(action.get("ops"), list):
        total = len(action["ops"])
        for n in sorted({1, 2, 4, 8, 16, 32, total}):
            if n > total:
                continue
            prefix = system.render_action({"ops": action["ops"][:n]})
            result[f"action_prefix_{n}"] = [
                {"role": "system", "content": exact_system},
                {
                    "role": "user",
                    "content": (
                        "Current state:\n" + state + "\n\nNext action: " + prefix
                        + "\nApply exactly this one action and report the resulting state."
                    ),
                },
            ]
    return result, arm, truth


def classify_error(error: str | None) -> str:
    if not error:
        return "accepted"
    low = error.lower()
    if "content_filter" in low and "jailbreak" in low:
        return "prompt_jailbreak_filter"
    if "content_filter" in low:
        return "content_filter"
    return "other_error"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", default="w6s24")
    ap.add_argument(
        "--cases", default="1000:1,1000:4,1002:1",
        help="comma-separated seed:position pairs; defaults include one accepted and two filtered prompts",
    )
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    requested = []
    for item in args.cases.split(","):
        seed, position = item.split(":", 1)
        requested.append((int(seed), int(position)))
    loaded = {}
    for seed in sorted({seed for seed, _ in requested}):
        meta, system, trace = cases_for_cell(
            "codetrace", args.cell, limit=1, seed0=seed
        )[0]
        if int(meta["seed"]) != seed:
            raise AssertionError(f"requested seed {seed}, generated {meta['seed']}")
        loaded[seed] = (meta, system, trace)
    jobs = []
    for seed, position in requested:
        if seed not in loaded:
            raise ValueError(f"seed {seed} was not generated")
        meta, system, trace = loaded[seed]
        matrix, arm, truth = variants(system, trace, position)
        schema = out_schema(system, truth, arm)
        for variant, messages in matrix.items():
            for rep in range(args.reps):
                jobs.append((meta, position, variant, rep, messages, schema))

    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
    ).strip()

    def one(job):
        meta, position, variant, rep, messages, schema = job
        client = AzureResponsesClient(
            "gpt-5.6-sol", reasoning_effort="high", timeout_s=args.timeout
        )
        error = None
        usage = {}
        stop = None
        try:
            reply = client.chat(
                messages, max_tokens=args.max_tokens, marker="STATE", schema=schema
            )
            usage = dict(reply.usage.__dict__)
            stop = reply.stop_reason
        except Exception as exc:  # provider policy is the outcome being measured
            error = repr(exc)
        system_text = "\n".join(
            str(message.get("content", "")) for message in messages if message["role"] == "system"
        )
        user_text = "\n".join(
            str(message.get("content", "")) for message in messages if message["role"] == "user"
        )
        return {
            "schema_version": 1,
            "record_kind": "provider_filter_ablation",
            "eval_commit": commit,
            "model": "gpt-5.6-sol",
            "provider": "azure56",
            "domain": "codetrace",
            "cell": args.cell,
            "instance_id": meta["instance_id"],
            "seed": meta["seed"],
            "position": position,
            "variant": variant,
            "rep": rep,
            "system_sha256": digest(system_text),
            "user_sha256": digest(user_text),
            "system_chars": len(system_text),
            "user_chars": len(user_text),
            "outcome": classify_error(error),
            "error": error,
            "stop_reason": stop,
            "usage": usage,
        }

    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(one, job) for job in jobs]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(
                f"seed={row['seed']} pos={row['position']} {row['variant']} rep={row['rep']} "
                f"=> {row['outcome']}"
            )
    rows.sort(key=lambda row: (row["seed"], row["position"], row["variant"], row["rep"]))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )

    from collections import Counter, defaultdict

    grouped = defaultdict(Counter)
    for row in rows:
        grouped[(row["seed"], row["position"], row["variant"])][row["outcome"]] += 1
    summary = out.with_suffix(".md")
    lines = [
        "# Codetrace Azure prompt-filter ablation", "",
        "These calls diagnose provider policy only and are excluded from model scores.", "",
        "| seed | position | variant | outcomes |",
        "|---:|---:|---|---|",
    ]
    for (seed, position, variant), counts in sorted(grouped.items()):
        text = ", ".join(f"{key}:{value}" for key, value in sorted(counts.items()))
        lines.append(f"| {seed} | {position} | {variant} | {text} |")
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> {out}\n-> {summary}")


if __name__ == "__main__":
    main()
