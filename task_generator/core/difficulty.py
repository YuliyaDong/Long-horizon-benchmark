"""Machine-readable task difficulty identity and realized workload profiles.

The declared spec is stable across seeds and never contains model results.  A
separate realized profile summarizes seed-specific oracle work.  Keeping the
two IDs separate lets analyses group one task design without pretending every
random instance has identical work.
"""

from __future__ import annotations

import math
from dataclasses import asdict, is_dataclass
from typing import Any

import numpy as np

from .util import canon, sha256


def _plain(value: Any) -> Any:
    return asdict(value) if is_dataclass(value) else value


def declared_spec(domain: str, generator_version: str, rule: Any, knobs: Any) -> dict:
    """Return the seed-independent, oracle-defined difficulty specification."""
    k = _plain(knobs)
    return {
        "schema_version": 1,
        "domain": domain,
        "generator_version": generator_version,
        "rule": _plain(rule),
        "steps_requested": int(k["steps_max"]),
        "state_width_declared": int(k["state_width"]),
        "chain_depth_declared": int(k.get("chain_depth", 1)),
        "implicitness_declared": int(k.get("implicitness", 1)),
        "notation": k.get("notation", "default"),
        # ``extra`` contains the full mechanism policy and domain-specific
        # scaling knobs.  It is declared input, not measured model difficulty.
        "extra": k.get("extra") or {},
    }


def spec_id(spec: dict) -> str:
    return sha256(canon(spec))[:12]


def _ledger_work(action: dict | None, before: dict) -> tuple[int, int, int, int]:
    action = action or {}
    op = action.get("op")
    legs = len(action.get("legs") or [])
    if op in ("transfer", "schedule"):
        return max(1, legs), max(1, legs), 1, max(0, legs - 1)
    if op == "undo":
        k = max(1, int(action.get("k", 1)))
        return k, k, 1, k
    if op == "repeat":
        refs = action.get("idx") or []
        repeats = max(1, int(action.get("n", 1)))
        recent = before.get("recent") or []
        nested = 0
        for idx in refs:
            if 1 <= int(idx) <= len(recent):
                item = recent[int(idx) - 1]
                nested += max(1, len(item.get("legs") or [])) if isinstance(item, dict) else 1
            else:
                nested += 1
        total = max(1, nested * repeats)
        return total, total, 1, total
    return 1, 1, 1, 0


def step_workload(
    domain: str,
    system: Any,
    before: Any,
    action: Any,
    after: Any,
    changed_fields: int,
) -> dict[str, int]:
    """Estimate oracle-defined per-step work and dependency structure.

    These are transparent structural proxies, not wall-clock instruction
    counts.  ``serial_depth`` distinguishes a critical path from independent
    fan-out, which is the distinction needed by the scaling ladder.
    """
    changed = max(1, int(changed_fields))
    ops_total = serial_depth = fanout = 1
    implicit_ops = 0

    if domain == "life":
        ops_total = int(getattr(system, "h", 1)) * int(getattr(system, "w", 1))
        fanout = ops_total
        implicit_ops = ops_total
    elif domain == "codetrace":
        ops_total = len((action or {}).get("ops") or []) or 1
        serial_depth = ops_total
    elif domain == "ledger":
        ops_total, serial_depth, fanout, implicit_ops = _ledger_work(action, before)
    elif domain == "s5perm":
        if (action or {}).get("op") == "cascade":
            rounds = max(1, int(action.get("rounds", 1)))
            blocks = max(1, int(getattr(system, "blocks", 1)))
            ops_total = 2 * rounds * blocks
            serial_depth = ops_total
            fanout = 1
            implicit_ops = ops_total
        else:
            ops = (action or {}).get("ops") or []
            ops_total = len(ops) or 1
            counts: dict[int, int] = {}
            for op in ops:
                block = int(op.get("blk", 0))
                counts[block] = counts.get(block, 0) + 1
            serial_depth = max(counts.values(), default=1)
            fanout = max(1, len(counts))
    elif domain in ("othello", "weiqi"):
        moves = (action or {}).get("moves") if isinstance(action, dict) else None
        plies = len(moves) if isinstance(moves, list) else 1
        ops_total = max(plies, changed)
        serial_depth = max(1, plies)
        implicit_ops = max(0, ops_total - plies)
    elif domain == "mines":
        ops_total = changed
        # Flood-fill cells are implicit consequences of one click.  The exact
        # graph radius is domain-specific; sqrt(size) is a declared proxy and
        # remains monotone in cascade size.
        clicks = (action or {}).get("clicks") if isinstance(action, dict) else None
        n_clicks = len(clicks) if isinstance(clicks, list) else 1
        serial_depth = max(n_clicks, int(math.ceil(math.sqrt(changed))))
        fanout = max(1, changed // serial_depth)
        implicit_ops = max(0, changed - 1)
    elif domain == "filesys":
        nodes = (before or {}).get("nodes", {}) if isinstance(before, dict) else {}
        op = (action or {}).get("op") if isinstance(action, dict) else None
        path = (action or {}).get("path") if isinstance(action, dict) else None
        if op == "batch":
            cmds = (action or {}).get("cmds") or []
            ops_total = max(len(cmds), changed)
            serial_depth = max(1, len(cmds))
            fanout = max(1, int(math.ceil(ops_total / serial_depth)))
            implicit_ops = max(0, changed - len(cmds))
        elif op == "acl_walk":
            hops = max(1, int((action or {}).get("hops", 1)))
            ops_total = serial_depth = implicit_ops = hops
            fanout = 1
        elif op == "acl_scan":
            rounds = max(1, int((action or {}).get("rounds", 1)))
            count = max(1, int((action or {}).get("count", 1)))
            ops_total = serial_depth = implicit_ops = rounds * count
            fanout = 1
        elif op == "acl" and path in nodes:
            targets = [p for p in nodes if p == path or p.startswith(path.rstrip("/") + "/")]
            rounds = max(1, int((action or {}).get("rounds", 1)))
            ops_total = max(1, len(targets)) * rounds
            base_depth = str(path).count("/")
            one_round = max((str(p).count("/") - base_depth + 1 for p in targets), default=1)
            serial_depth = one_round * rounds
            fanout = max(1, int(math.ceil(ops_total / serial_depth)))
            implicit_ops = ops_total
        else:
            ops_total = changed
            after_nodes = (after or {}).get("nodes", {}) if isinstance(after, dict) else {}
            serial_depth = max((str(p).count("/") for p in after_nodes), default=1)
            serial_depth = max(1, min(serial_depth, ops_total))
            fanout = max(1, int(math.ceil(ops_total / serial_depth)))
            implicit_ops = max(0, changed - 1)
    else:
        ops_total = changed
        implicit_ops = max(0, changed - 1)

    return {
        "ops_total": int(max(1, ops_total)),
        "serial_depth": int(max(1, serial_depth)),
        "fanout": int(max(1, fanout)),
        "changed_fields": int(changed_fields),
        "implicit_ops": int(max(0, implicit_ops)),
    }


def _stats(values: list[int]) -> dict[str, float | int]:
    a = np.asarray(values, dtype=float)
    return {
        "min": int(np.min(a)),
        "p50": float(np.median(a)),
        "p90": float(np.quantile(a, 0.9)),
        "max": int(np.max(a)),
        "mean": float(np.mean(a)),
    }


def realized_profile(rows: list[dict[str, int]]) -> dict:
    if not rows:
        raise ValueError("workload profile requires at least one step")
    metrics = ("ops_total", "serial_depth", "fanout", "changed_fields", "implicit_ops")
    return {
        "schema_version": 1,
        "steps_realized": len(rows),
        **{name: _stats([int(row[name]) for row in rows]) for name in metrics},
    }


def profile_id(profile: dict) -> str:
    return sha256(canon(profile))[:12]


def case_metadata(meta: dict, system: Any, trace: Any) -> dict:
    """Return schema-v3 difficulty metadata for released or generated cases.

    Released schema-v2 instances do not contain the new IDs.  Reconstructing
    them from their content-addressed trace keeps old benchmark files readable
    without mutating the frozen corpus.
    """
    spec = meta.get("difficulty_spec") or declared_spec(
        str(meta["domain"]),
        str(meta["generator_version"]),
        meta["rule"],
        meta["knobs"],
    )
    profile = (meta.get("measured") or {}).get("workload_profile")
    if not profile:
        rows = [
            step_workload(
                str(meta["domain"]),
                system,
                trace.states[i],
                None if trace.actions is None else trace.actions[i],
                trace.states[i + 1],
                trace.changed[i],
            )
            for i in range(trace.steps)
        ]
        profile = realized_profile(rows)
    return {
        "difficulty_spec": spec,
        "difficulty_spec_id": meta.get("difficulty_spec_id") or spec_id(spec),
        "workload_profile": profile,
        "workload_profile_id": meta.get("workload_profile_id") or profile_id(profile),
        "steps_requested": int(meta["knobs"]["steps_max"]),
        "steps_realized": int(trace.steps),
    }
