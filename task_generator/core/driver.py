"""通用生成驱动：滚一条最长轨迹、测量、过闸门、落盘。

步数是判分窗口而非生成参数（spec §5.1）：每个 seed 只生成一条 steps_max 长的轨迹，
所有前缀在判分时切出来。
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .budget import ntok
from .difficulty import declared_spec, profile_id, realized_profile, spec_id, step_workload
from .gates import run_gates
from .interfaces import Knobs, Measured, RuleSpec, TaskGenerator, TaskInstance
from .trace import Trace
from .util import canon, instance_id, rng_for

REPO = Path(__file__).resolve().parents[2]


def rollout(system, actions, steps: int) -> tuple[list[Any], list[int], float]:
    t0 = time.perf_counter()
    states = [system.initial()]
    changed = []
    for i in range(steps):
        a = None if actions is None else actions[i]
        nxt = system.step(states[-1], a)
        changed.append(system.changed_fields(states[-1], nxt))
        states.append(nxt)
    return states, changed, (time.perf_counter() - t0) * 1000.0


def count_mechanisms(actions) -> dict[str, int]:
    """统计动作流里各机制的实际出现次数（op 名即机制名）。"""
    if not actions:
        return {}
    out: dict[str, int] = {}
    alias = {"schedule": "defer", "undo": "undo", "repeat": "loop", "amend": "amend"}
    for a in actions:
        if isinstance(a, dict) and a.get("op") in alias:
            k = alias[a["op"]]
            out[k] = out.get(k, 0) + 1
    return out


def measure(system, states, changed, runtime_ms: float, seed: int) -> Measured:
    n = max(1, system.n_fields(states[0]))
    # copy-forward 基线：同时看全状态与签名通道，取更宽松者（保守）
    cf_exact = 0
    for i in range(len(states) - 1):
        if canon(states[i + 1]) == canon(states[i]):
            cf_exact += 1
        else:
            break
    cf_sig = 0
    for i in range(len(states) - 1):
        if system.signature(states[i + 1]) == system.signature(states[i]):
            cf_sig += 1
        else:
            break
    # 周期/静止检测
    seen: dict[str, int] = {}
    cycle_at = None
    for i, s in enumerate(states):
        k = canon(s)
        if k in seen:
            cycle_at = i
            break
        seen[k] = i

    rng = rng_for(seed, "probe_cost")
    q, ans = system.probe(states[len(states) // 2], rng)
    # Use the maximum over the actual trajectory.  Initial-state cost silently
    # underestimates growing tasks (filesystem trees, deferred queues) and could
    # let a benchmark pass the output-budget gate even though late steps cannot
    # physically fit.  max*steps is intentionally conservative.
    graded_states = states[1:] or states
    tok = {
        "snapshot": max(ntok(system.render(st)) for st in graded_states),
        "signature": max(ntok(" ".join(map(str, system.signature(st)))) for st in graded_states),
        "probe": ntok(ans),
    }
    return Measured(
        mean_changed_fields=sum(changed) / max(1, len(changed)),
        min_changed_fields=min(changed) if changed else 0,
        max_changed_fields=max(changed) if changed else 0,
        change_rate=(sum(changed) / max(1, len(changed))) / n,
        copy_forward_survives=max(cf_exact, cf_sig),
        cycle_detected_at=cycle_at,
        tok_per_step=tok,
        oracle_runtime_ms=runtime_ms,
    )


def generate_one(
    gen: TaskGenerator,
    seed: int,
    knobs: Knobs,
    rule: RuleSpec | None = None,
    *,
    category: str | None = None,
    write: bool = True,
    gate_output_budget: int | None = None,
) -> tuple[TaskInstance, Trace, Any]:
    rule = rule or gen.default_rule
    system = gen.build(seed, knobs, rule)
    actions = gen.actions(system, seed, knobs)
    states, changed, ms = rollout(system, actions, knobs.steps_max)
    m = measure(system, states, changed, ms, seed)
    workload_rows = [
        step_workload(
            gen.domain,
            system,
            states[i],
            None if actions is None else actions[i],
            states[i + 1],
            changed[i],
        )
        for i in range(knobs.steps_max)
    ]
    m.workload_profile = realized_profile(workload_rows)
    difficulty = declared_spec(gen.domain, gen.version, rule, knobs)
    from .mechanisms import describe, resolve

    active = resolve(gen.domain, knobs.extra, seed)
    m.mech_active = describe(active)
    m.mech_used = count_mechanisms(actions)

    iid = instance_id(gen.domain, gen.version, seed, knobs, rule)
    trace = Trace(gen.domain, iid, states, actions, changed)
    gate_kwargs = (
        {} if gate_output_budget is None else {"output_budget": int(gate_output_budget)}
    )
    gr = run_gates(
        gen, system, seed, knobs, rule, states, actions, m, trace.digest(), **gate_kwargs
    )

    inst = TaskInstance(
        instance_id=iid,
        domain=gen.domain,
        generator_version=gen.version,
        seed=seed,
        rule=rule,
        knobs=knobs,
        measured=m,
        trace_sha256=trace.digest(),
        steps=knobs.steps_max,
        actions=actions,
        difficulty_spec=difficulty,
        difficulty_spec_id=spec_id(difficulty),
        workload_profile_id=profile_id(m.workload_profile),
        gates=gr.passed,
        gate_notes=gr.notes,
    )
    if write and gr.ok:
        # 目录一律用规范域名：别名（如 --domain gol）不得产生影子题库目录
        cat = gen.domain
        root = REPO / "benchmark" / cat
        trace.save(root / "traces")
        with (root / "instances.jsonl").open("a", encoding="utf-8") as f:
            f.write(canon(asdict(inst)) + "\n")
    return inst, trace, system


def load_instances(category: str) -> list[dict]:
    from .registry import resolve_domain

    p = REPO / "benchmark" / resolve_domain(category) / "instances.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
