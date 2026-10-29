#!/usr/bin/env python3
"""golden-seed 回归 + 闸门自检。直接 `python tests/test_golden.py` 运行（无需 pytest）。

规范：任何非预期的 trace 摘要变动都必须失败——它意味着 generator 的行为改变了，
必须升 major 版本并换 instance_id（spec §4）。摘要基线通过 `--update` 重新固化。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from task_generator.core import registry
from task_generator.core.driver import generate_one

GOLDEN = Path(__file__).with_name("golden.json")
SEED = 1000


def compute() -> dict:
    out = {}
    for cat in registry.DOMAINS:
        gen = registry.get(cat)
        knobs = registry.cell_knobs(cat, "easy")
        rule = registry.rule_for(cat, "default")
        inst, tr, system = generate_one(gen, SEED, knobs, rule, category=cat, write=False)
        out[cat] = {
            "version": gen.version,
            "instance_id": inst.instance_id,
            "digest": tr.digest(),
            "steps": inst.steps,
            "change_rate": round(inst.measured.change_rate, 6),
            "copy_forward_survives": inst.measured.copy_forward_survives,
            "gates": inst.gates,
        }
    return out


def main() -> int:
    cur = compute()
    if "--update" in sys.argv or not GOLDEN.exists():
        GOLDEN.write_text(json.dumps(cur, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"已固化基线 -> {GOLDEN}")
        return 0
    old = json.loads(GOLDEN.read_text(encoding="utf-8"))
    bad = 0
    for cat, c in cur.items():
        o = old.get(cat)
        if o is None:
            print(f"[新增] {cat}（用 --update 固化）")
            continue
        if c["digest"] != o["digest"]:
            print(f"[失败] {cat} trace 摘要变动：{o['digest'][:12]} -> {c['digest'][:12]}")
            bad += 1
        for g, ok in c["gates"].items():
            if not ok:
                print(f"[失败] {cat} 闸门 {g} 不通过")
                bad += 1
    print("golden-seed 回归通过" if not bad else f"{bad} 项失败")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
