#!/usr/bin/env python3
"""Fresh-context, ground-truth-prestate measurement of position-specific p_i.

Each call receives only the rules, oracle state at i-1, and action i.  Results
are append-only and resumable by (config, instance, position, repetition).

Examples:
  python scripts/run_position.py --category gol --cell hard --provider azure56 \
      --model gpt-5.6-sol --positions linspace:8 --repeats 3 --workers 2
  python scripts/run_position.py --category ledger --cell medium_defer \
      --positions all --repeats 5 --channel snapshot
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.runner.cases import cases_for_cell
from eval.runner.client import (
    AzureResponsesClient,
    GLMClient,
    LocalChatClient,
    MockClient,
    OAIClient,
)
from eval.runner.protocol import run_position_step
from eval.runner.store import RunStore, make_run_key
from eval.runner.result_schema import parser_contract
from task_generator.core import registry
from task_generator.core.difficulty import case_metadata
from task_generator.core.driver import REPO
from task_generator.core.util import canon, sha256


def parse_positions(spec: str, steps: int) -> list[int]:
    if spec == "all":
        return list(range(1, steps + 1))
    if spec.startswith("linspace:"):
        n = max(2, int(spec.split(":", 1)[1]))
        return sorted({1 + round(i * (steps - 1) / (n - 1)) for i in range(n)})
    if spec.startswith("range:"):
        parts = [int(x) for x in spec.split(":")[1:]]
        if len(parts) not in (2, 3):
            raise ValueError("range syntax is range:start:stop[:stride]")
        start, stop = parts[:2]
        stride = parts[2] if len(parts) == 3 else 1
        return list(range(start, stop + 1, stride))
    return sorted({int(x) for x in spec.split(",") if x.strip()})


def client_for(args, *, rep: int, tag: str):
    if args.model == "mock":
        return MockClient(args.mock_p, seed=rep, tag=tag)
    if args.provider == "azure56":
        return AzureResponsesClient(
            args.model, reasoning_effort=args.effort_name, timeout_s=args.timeout
        )
    if args.provider == "tuzi":
        return OAIClient(args.model, args.effort_level, args.temperature, timeout_s=args.timeout)
    if args.provider == "local_chat":
        return LocalChatClient(
            args.model, args.effort_level, args.temperature, timeout_s=args.timeout
        )
    return GLMClient(args.model, args.effort_level, args.temperature, timeout_s=args.timeout)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", "--category", dest="domain", required=True,
                    help=f"域名（接受旧名）：{' '.join(sorted(registry.DOMAINS))}")
    ap.add_argument("--cells", "--cell", dest="cells", required=True, help="单个格名")
    ap.add_argument(
        "--provider", default="azure56", choices=["azure56", "glm", "tuzi", "local_chat"]
    )
    ap.add_argument("--model", default="gpt-5.6-sol")
    ap.add_argument("--mock-p", "--p", dest="mock_p", type=float, default=0.93,
                    help="mock single-step accuracy")
    ap.add_argument("--positions", default="all", help="all | linspace:N | range:A:B[:S] | 1,4,8")
    ap.add_argument("--instances", type=int, default=3)
    ap.add_argument("--reps", "--repeats", dest="reps", type=int, default=5)
    ap.add_argument("--seed-start", "--seed0", dest="seed_start", type=int, default=1000)
    ap.add_argument("--channel", choices=["snapshot", "signature"], default="snapshot")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--effort", "--reasoning-effort", "--thinking", dest="effort", default=None,
                    help="minimal/low/medium/high/max 或整数 0..4")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--structured", action="store_true")
    ap.add_argument("--derive", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-replies", action="store_true")
    ap.add_argument("--batch-id", default=None, help="实验批次标签，写入每条原始记录")
    args = ap.parse_args()
    # 推理预算：一个旋钮两种表示（客户端要整数档，Responses API 要档位名）
    _LEVELS = {"minimal": 0, "low": 1, "medium": 2, "high": 3, "max": 4}
    args.domain = registry.resolve_domain(args.domain)  # 旧域名走别名层
    args.cells = registry.resolve_cell(args.domain, args.cells)
    eval_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
    ).strip()
    if args.effort is None:  # 沿用旧默认：厂商默认预算，azure 记为 high
        args.effort_level, args.effort_name = None, "high"
    else:
      try:
        args.effort_level = int(args.effort)
        args.effort_name = {v: k for k, v in _LEVELS.items()}.get(args.effort_level, "high")
      except ValueError:
        args.effort_name = str(args.effort)
        if args.effort_name not in _LEVELS:
            ap.error(f"--effort 需为 {'/'.join(_LEVELS)} 或整数 0..4，收到 {args.effort_name!r}")
        args.effort_level = _LEVELS[args.effort_name]

    cases = cases_for_cell(args.domain, args.cells, args.instances, args.seed_start)
    parser_ids = {parser_contract(system) for _meta, system, _trace in cases}
    if len(parser_ids) != 1:
        raise ValueError(f"position batch mixes parser contracts: {sorted(parser_ids)}")
    parser_id = next(iter(parser_ids))
    effective_effort = (
        args.effort_name if args.provider == "azure56" and args.model != "mock" else None
    )
    effective_provider = "mock" if args.model == "mock" else args.provider
    cfg = {
        "kind": "position_step",
        "provider": effective_provider,
        "model": args.model,
        "category": args.domain,
        "cell": args.cells,
        "channel": args.channel,
        "reasoning_effort": effective_effort,
        "thinking": args.effort_level,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "structured": args.structured,
        "derive": args.derive,
        "probe": False,
        "mock_p": args.mock_p if args.model == "mock" else None,
        "eval_commit": eval_commit,
        "parser_contract": parser_id,
    }
    config_id = sha256(canon(cfg))[:12]
    out = Path(args.out) if args.out else REPO / "results" / f"positions-{args.model}-{args.domain}-{args.cells}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    store = RunStore(out)

    jobs = []
    already_done = 0
    for meta, system, trace in cases:
        positions = parse_positions(args.positions, len(trace.states) - 1)
        if any(p < 1 or p >= len(trace.states) for p in positions):
            raise ValueError(f"positions must be within 1..{len(trace.states)-1}")
        for position in positions:
            for rep in range(args.reps):
                run_key = make_run_key(
                    batch_id=args.batch_id,
                    instance_id=meta["instance_id"],
                    arm_id="position_step",
                    position=position,
                    rep=rep,
                    config_id=config_id,
                    record_kind="position_step",
                )
                if store.should_run(run_key):
                    jobs.append((meta, system, trace, position, rep, run_key))
                else:
                    already_done += 1

    def one(job):
        meta, system, trace, position, rep, run_key = job
        difficulty = case_metadata(meta, system, trace)
        tag = f"{meta['instance_id']}|position{position}|rep{rep}|{config_id}"
        client = client_for(args, rep=rep, tag=tag)
        result = run_position_step(
            system,
            trace,
            position,
            client,
            channel=args.channel,
            max_tokens=args.max_tokens,
            structured=args.structured,
            derive=args.derive,
        )
        row = {
            "schema_version": 3,
            "record_kind": "position_step",
            "eval_commit": eval_commit,
            "batch_id": args.batch_id,
            "config": cfg,
            "config_id": config_id,
            "model": args.model,
            "category": args.domain,
            "domain": meta["domain"],
            "cell": args.cells,
            "instance_id": meta["instance_id"],
            "generator_version": meta["generator_version"],
            "trace_sha256": meta["trace_sha256"],
            "parser_contract": parser_id,
            "seed": meta["seed"],
            "steps": meta["steps"],
            "position": position,
            "position_frac": (position - 1) / max(1, meta["steps"] - 1),
            "rep": rep,
            **difficulty,
            "steps_observed": 0 if result.get("error") else 1,
            "completion_status": (
                "filtered"
                if result.get("error") and "content_filter" in str(result["error"]).lower()
                else "interrupted"
                if result.get("error")
                else "complete"
            ),
            "model_status": (
                "not_observed"
                if result.get("error")
                else "unparseable"
                if result.get("parse_fail")
                else "correct"
                if result.get("ok")
                else "incorrect"
            ),
            "infra_status": "failed" if result.get("error") else "ok",
            **result,
        }
        if not args.save_replies:
            row.pop("reply", None)
            row.pop("truth", None)
        return run_key, row

    print(f"config={config_id} jobs={len(jobs)} already_done={already_done} -> {out}")
    for meta, _system, _trace, position, rep, run_key in jobs:
        store.mark_running(
            run_key,
            {
                "batch_id": args.batch_id,
                "instance_id": meta["instance_id"],
                "category": args.domain,
                "cell": args.cells,
                "position": position,
                "rep": rep,
                "config_id": config_id,
            },
        )
    completed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(one, job) for job in jobs]
        for future in as_completed(futures):
            run_key, row = future.result()
            status = (
                "terminal_model_filter"
                if row.get("error") and "content_filter" in str(row["error"]).lower()
                else "retryable_infra"
                if row.get("error")
                else "complete"
            )
            store.commit(run_key, row, status=status)
            completed += 1
            print(
                f"[{completed}/{len(jobs)}] {row['instance_id'].split('/')[-1]} "
                f"t={row['position']:02}/{row['steps']} {row['step_type']:12} "
                f"rep={row['rep']} ok={int(row['ok'])} "
                f"tok={row['usage'].get('completion_tok',0)+row['usage'].get('reasoning_tok',0)}"
                + (f" ERROR={row['error']}" if row.get("error") else "")
            )


if __name__ == "__main__":
    main()
