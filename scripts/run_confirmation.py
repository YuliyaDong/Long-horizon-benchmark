#!/usr/bin/env python3
"""Plan or execute one locked shard of a preregistered confirmation batch.

The first executing shard writes an ignored lock under the result directory.
Every later shard must match its git commit and normalized spec hash.  This
prevents a long, resumable batch from silently pooling evaluator revisions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from task_generator.core.driver import REPO
from task_generator.core import registry
from task_generator.core.difficulty import declared_spec, spec_id
from task_generator.core.util import canon


@dataclass(frozen=True)
class Shard:
    cell_index: int
    shard_index: int
    domain: str
    cell: str
    seed_start: int
    instances: int
    reps: int


def load_spec(path: Path) -> dict[str, Any]:
    spec = json.loads(path.read_text(encoding="utf-8"))
    if str(spec.get("status", "")).startswith("void_"):
        raise ValueError(
            f"confirmation spec is void and must not execute: {spec.get('void_reason', path)}"
        )
    required = {
        "batch_id", "provider", "model", "cells", "seed_start", "instances",
        "reps", "shard_instances", "arm", "effort", "max_tokens", "timeout",
        "structured", "probe", "format_retries", "save_transcript",
    }
    missing = sorted(required - set(spec))
    if missing:
        raise ValueError(f"confirmation spec missing fields: {missing}")
    if not spec["cells"] or int(spec["instances"]) < 1 or int(spec["reps"]) < 1:
        raise ValueError("confirmation spec requires cells, instances, and reps")
    if int(spec["shard_instances"]) < 1:
        raise ValueError("shard_instances must be positive")
    if bool(spec["probe"]) or int(spec["format_retries"]) != 0:
        raise ValueError("confirmation policy requires probe=false and format_retries=0")
    frozen_ids = spec.get("difficulty_spec_ids")
    if frozen_ids is not None and frozen_ids != cell_spec_ids(spec):
        raise ValueError("confirmation difficulty_spec_ids do not match the registered cells")
    return spec


def plan_shards(spec: dict[str, Any]) -> list[Shard]:
    out = []
    total = int(spec["instances"])
    width = int(spec["shard_instances"])
    for cell_index, item in enumerate(spec["cells"]):
        shard_index = 0
        offset = 0
        while offset < total:
            count = min(width, total - offset)
            out.append(
                Shard(
                    cell_index=cell_index,
                    shard_index=shard_index,
                    domain=str(item["domain"]),
                    cell=str(item["cell"]),
                    seed_start=int(spec["seed_start"]) + offset,
                    instances=count,
                    reps=int(spec["reps"]),
                )
            )
            shard_index += 1
            offset += count
    return out


def spec_hash(spec: dict[str, Any]) -> str:
    return hashlib.sha256(canon(spec).encode("utf-8")).hexdigest()


def cell_spec_ids(spec: dict[str, Any]) -> dict[str, str]:
    out = {}
    for item in spec["cells"]:
        domain, cell = str(item["domain"]), str(item["cell"])
        gen = registry.get(domain)
        knobs = registry.cell_knobs(domain, cell)
        out[f"{domain}/{cell}"] = spec_id(
            declared_spec(domain, gen.version, gen.default_rule, knobs)
        )
    return out


def git_text(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()


def require_frozen_git() -> str:
    dirty = git_text("status", "--porcelain", "--untracked-files=no")
    if dirty:
        raise RuntimeError("refusing confirmation launch: tracked worktree is dirty")
    head = git_text("rev-parse", "HEAD")
    origin = git_text("rev-parse", "origin/main")
    if head != origin:
        raise RuntimeError(
            f"refusing confirmation launch: HEAD {head[:12]} != origin/main {origin[:12]}"
        )
    return head


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


def ensure_lock(spec: dict[str, Any], lock_path: Path, eval_commit: str) -> dict[str, Any]:
    expected = {
        "schema_version": 1,
        "batch_id": spec["batch_id"],
        "spec_sha256": spec_hash(spec),
        "eval_commit": eval_commit,
        "difficulty_spec_ids": cell_spec_ids(spec),
    }
    if lock_path.exists():
        actual = json.loads(lock_path.read_text(encoding="utf-8"))
        if actual != expected:
            raise RuntimeError(
                "confirmation lock mismatch; do not mix shards across specs or evaluator commits"
            )
        return actual
    atomic_json(lock_path, expected)
    return expected


def shard_command(spec: dict[str, Any], shard: Shard, root: Path) -> list[str]:
    stem = f"{shard.domain}-cell{shard.cell_index}-shard{shard.shard_index:02d}"
    command = [
        sys.executable,
        str(REPO / "scripts" / "run.py"),
        "--domain", shard.domain,
        "--cells", shard.cell,
        "--provider", str(spec["provider"]),
        "--model", str(spec["model"]),
        "--arms", str(spec["arm"]),
        "--effort", str(spec["effort"]),
        "--temperature", str(spec.get("temperature", 0.0)),
        "--max-tokens", str(int(spec["max_tokens"])),
        "--timeout", str(float(spec["timeout"])),
        "--format-retries", str(int(spec["format_retries"])),
        "--instances", str(shard.instances),
        "--seed-start", str(shard.seed_start),
        "--reps", str(shard.reps),
        "--batch-id", str(spec["batch_id"]),
        "--out", str(root / "raw" / f"{stem}.jsonl"),
        "--strict-seeds",
    ]
    if bool(spec["structured"]):
        command.append("--structured")
    if not bool(spec["probe"]):
        command.append("--no-probe")
    if bool(spec["save_transcript"]):
        command.append("--save-transcript")
    return command


def validate_shard_seeds(shard: Shard, actual: list[int]) -> None:
    expected = list(range(shard.seed_start, shard.seed_start + shard.instances))
    if actual != expected:
        raise RuntimeError(
            f"confirmation shard seed mismatch: expected {expected}, got {actual}; "
            "a failed generation gate must not be silently replaced by a later seed"
        )


def preflight_shard(shard: Shard, *, output_budget: int) -> str:
    from eval.runner.cases import cases_for_cell

    cases = cases_for_cell(
        shard.domain,
        shard.cell,
        shard.instances,
        shard.seed_start,
        strict_seeds=True,
        gate_output_budget=output_budget,
    )
    validate_shard_seeds(shard, [int(meta["seed"]) for meta, _system, _trace in cases])
    ids = {str(meta["difficulty_spec_id"]) for meta, _system, _trace in cases}
    if len(ids) != 1:
        raise RuntimeError(f"confirmation shard contains mixed difficulty specs: {sorted(ids)}")
    return next(iter(ids))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--spec", default="experiments/gpt56-confirmation-v2.json",
        help="confirmation JSON spec relative to repository root",
    )
    ap.add_argument("--cell-index", type=int)
    ap.add_argument("--shard-index", type=int)
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()

    spec_path = (REPO / args.spec).resolve()
    spec_path.relative_to(REPO)
    spec = load_spec(spec_path)
    shards = plan_shards(spec)
    root = REPO / "results" / "experiments" / str(spec["batch_id"])
    selected = [
        shard for shard in shards
        if (args.cell_index is None or shard.cell_index == args.cell_index)
        and (args.shard_index is None or shard.shard_index == args.shard_index)
    ]
    if not selected:
        raise SystemExit("no matching confirmation shard")

    print(
        f"spec={spec_path.relative_to(REPO)} sha256={spec_hash(spec)[:12]} "
        f"cells={len(spec['cells'])} shards={len(shards)} runs={int(spec['instances'])*int(spec['reps'])*len(spec['cells'])}"
    )
    for shard in selected:
        print(
            f"cell[{shard.cell_index}] {shard.domain}/{shard.cell} shard={shard.shard_index:02d} "
            f"seeds={shard.seed_start}..{shard.seed_start+shard.instances-1} "
            f"instances={shard.instances} reps={shard.reps}"
        )
    if not args.execute:
        return
    if args.cell_index is None or args.shard_index is None or len(selected) != 1:
        raise SystemExit("--execute requires exactly one --cell-index and --shard-index")

    commit = require_frozen_git()
    actual_spec_id = preflight_shard(
        selected[0], output_budget=int(spec["max_tokens"])
    )
    expected_spec_id = cell_spec_ids(spec)[f"{selected[0].domain}/{selected[0].cell}"]
    if actual_spec_id != expected_spec_id:
        raise RuntimeError(
            f"preflight difficulty spec mismatch: expected {expected_spec_id}, got {actual_spec_id}"
        )
    lock = ensure_lock(spec, root / "confirmation-lock.json", commit)
    print(f"locked eval_commit={lock['eval_commit']} difficulty_spec_id={actual_spec_id}")
    command = shard_command(spec, selected[0], root)
    subprocess.run(command, cwd=REPO, check=True)


if __name__ == "__main__":
    main()
