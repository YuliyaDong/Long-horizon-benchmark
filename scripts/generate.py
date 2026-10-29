#!/usr/bin/env python3
"""生成题目并过九道闸门。

  python scripts/generate.py --domain life --cells w2s24 --per-cell 8
  python scripts/generate.py --all --n 6          # 每类每格各 n 个 seed
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from task_generator.core import registry
from task_generator.core.driver import REPO, generate_one


def batch(category: str, cell: str, n: int, variant: str, seed0: int, quiet=False):
    category = registry.resolve_domain(category)
    gen = registry.get(category)
    knobs = registry.cell_knobs(category, cell)
    rule = registry.rule_for(category, variant)
    kept, rejected, skipped = [], [], []
    seed = seed0
    tried = 0
    while len(kept) < n and tried < n * 12:
        tried += 1
        try:
            inst, _, _ = generate_one(gen, seed, knobs, rule, category=category)
        except Exception as e:
            skipped.append((seed, repr(e)[:80]))
            seed += 1
            continue
        if all(inst.gates.values()):
            kept.append(inst)
        else:
            bad = [g for g, ok in inst.gates.items() if not ok]
            rejected.append((seed, bad, {g: inst.gate_notes.get(g, "") for g in bad}))
        seed += 1
    if not quiet:
        m = kept[0].measured if kept else None
        print(
            f"[{category}/{cell}/{variant}] 保留 {len(kept)}/{tried} 试；"
            f"闸门拒 {len(rejected)}，生成异常 {len(skipped)}"
            + (
                f"；change_rate≈{m.change_rate:.3f} copy_survives={m.copy_forward_survives} "
                f"tok/step(sig)={m.tok_per_step['signature']} snap={m.tok_per_step['snapshot']}"
                if m
                else ""
            )
        )
        for s, bad, notes in rejected[:3]:
            print(f"   拒 seed={s} 闸门{bad} {notes}")
        for s, e in skipped[:3]:
            print(f"   跳 seed={s} {e}")
    return kept, rejected, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", "--category", dest="domain")
    ap.add_argument("--variant", default="default")
    ap.add_argument("--per-cell", "--n", dest="per_cell", type=int, default=6,
                    help="每格生成几个 seed")
    ap.add_argument("--seed-start", "--seed0", dest="seed_start", type=int, default=1000)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--cells", "--cell", dest="cells", default="w2s24",
                    help="要生成的格，逗号分隔")
    ap.add_argument("--fresh", action="store_true", help="先清空目标题库")
    a = ap.parse_args()

    cats = list(registry.DOMAINS) if a.all else [a.domain]
    if a.fresh:
        for c in cats:
            p = REPO / "benchmark" / c / "instances.jsonl"
            if p.exists():
                p.unlink()
    tot = 0
    for c in cats:
        for cell in a.cells.split(","):
            kept, _, _ = batch(c, cell, a.per_cell, a.variant, a.seed_start)
            tot += len(kept)
    print(f"共保留 {tot} 个实例 -> benchmark/*/instances.jsonl")


if __name__ == "__main__":
    main()
