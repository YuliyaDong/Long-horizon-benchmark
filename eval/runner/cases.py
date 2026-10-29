"""Authoritative loading/generation of benchmark cases for evaluation scripts."""

from __future__ import annotations

from dataclasses import asdict

from task_generator.core import registry
from task_generator.core.driver import generate_one, load_instances, rollout
from task_generator.core.interfaces import Knobs, RuleSpec
from task_generator.core.trace import Trace


def load_case(category: str, row: dict):
    """Replay a stored instance and verify its content-addressed trace."""
    gen = registry.get(category)
    knobs = Knobs(**row["knobs"])
    rule = RuleSpec(**row["rule"])
    system = gen.build(row["seed"], knobs, rule)
    actions = row.get("actions")
    states, changed, _ = rollout(system, actions, row["steps"])
    trace = Trace(category, row["instance_id"], states, actions, changed)
    if trace.digest() != row["trace_sha256"]:
        raise AssertionError(f"trace digest mismatch: {row['instance_id']}")
    return system, trace


def cases_for_cell(
    category: str,
    cell: str | None,
    limit: int,
    seed0: int = 1000,
    *,
    strict_seeds: bool = False,
    gate_output_budget: int | None = None,
    offset: int = 0,
    variant: str = "default",
) -> list[tuple[dict, object, Trace]]:
    """Return identical gate-passing cases for trajectory and position runs.

    Released cells are replayed from ``benchmark``.  Experimental dynamic or
    scaling cells are deterministically generated in memory, so screening does
    not silently mutate the released suite.
    """
    if strict_seeds and cell is None:
        raise ValueError("strict seed generation requires an explicit cell")
    if cell is None:
        rows = load_instances(category)[offset : offset + limit]
        return [(row, *load_case(category, row)) for row in rows]

    want = registry.cell_knobs(category, cell)
    if strict_seeds:
        out: list[tuple[dict, object, Trace]] = []
        failures = []
        gen = registry.get(category)
        for seed in range(seed0, seed0 + limit):
            inst, trace, system = generate_one(
                gen,
                seed,
                want,
                category=category,
                write=False,
                rule=registry.rule_for(category, variant),
                gate_output_budget=gate_output_budget,
            )
            failed = {
                name: inst.gate_notes.get(name, "")
                for name, passed in inst.gates.items()
                if not passed
            }
            if failed:
                failures.append({"seed": seed, "failed_gates": failed})
            else:
                out.append((asdict(inst), system, trace))
        if failures:
            raise RuntimeError(
                f"strict seed generation failed for {category}/{cell}: {failures}"
            )
        return out

    # `offset` 用于**分片并行**：同一个格的 20 个实例可以拆成 4 个进程各跑 5 个，
    # 墙钟从「20×步数」降到「5×步数」。不加偏移就只能整格串行。
    # 非 default 变体不能走题库重放：库里存的是 default 外衣生成的实例，
    # 而变体换的是**表面叙事**（s5perm 的三件外衣就是为反 Goodhart 设计的）。
    # 拿 default 的题当变体的题用，会静默地测成同一件外衣。
    rows = ([] if variant != "default"
            else [row for row in load_instances(category) if row["knobs"] == asdict(want)])
    if len(rows) >= offset + limit:
        return [(row, *load_case(category, row)) for row in rows[offset : offset + limit]]

    # 现生成这条路径也必须吃 `offset`，语义与上面入库那条一致：**跳过前 offset 个过闸门的实例**。
    # 不吃的后果是静默的：2026-08-04 的 v6 探针里 6 个「模型 × 格」各开了两个分片
    # （off=0 与 off=2），因为这几个新格还没入库而走了这里，两片跑的是**同一批 2 个实例**。
    # 表面上是 4 条 run，实际只有 2 个实例，首错步于是成对出现（65,65,65,68 / 9,9,9,110），
    # 按实例聚类的区间因此假窄。分片必须错开，否则并行只是把同一件事算两遍。
    out: list[tuple[dict, object, Trace]] = []
    gen = registry.get(category)
    seed = seed0
    skipped = 0
    while len(out) < limit and seed < seed0 + (limit + offset) * 20:
        inst, trace, system = generate_one(gen, seed, want, registry.rule_for(category, variant),
                                          category=category, write=False)
        if all(inst.gates.values()):
            if skipped < offset:
                skipped += 1
            else:
                out.append((asdict(inst), system, trace))
        seed += 1
    if len(out) < limit:
        raise RuntimeError(
            f"only generated {len(out)}/{limit} passing {category}/{cell} cases"
            f"（已跳过 {skipped}/{offset} 个偏移实例）"
        )
    return out
