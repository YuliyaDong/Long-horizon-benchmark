#!/usr/bin/env python3
"""地平线的**算力单价**：买到 B50 步要花多少思考 token。

  python scripts/cprs.py --results "results/breakage*.jsonl"

## 为什么需要这个指标

只报 B50（或 q）会把「同 effort 设定」当成「同算力」，而它们差好几倍。
2026-08-11 实测：`gpt-5.6` 的三个变体在同一个 `effort=high` 下每步思考量比 5.4/5.5
少 **1.4–4.5 倍**（`weiqi` 上 150 对 677）。`effort` 参数是生效的 —— 两个模型都回显
`effort=high`，在简单算术题上思考量也相近 —— 是 5.6 在这些任务上**自己选择少想**。

于是「5.6 弱于 5.5」这个读法完全取决于单位：

| 域 | 按 B50 | 按算力 |
|---|---|---|
| `weiqi` | 5.5 好 1.8× | **5.6-sol 省 8.3×** |
| `s5perm` | 5.5 好 6× | **5.6-sol 省 8.6×** |

⇒ `gpt-5.5` 是**多花算力换更长的地平线**，`gpt-5.6-sol` 是**少花算力拿短一些的地平线**。
两句都对，指标不同而已。README 里的 CPRS（可靠步骤单价）就是为这件事定义的。

## 口径与它的三个限制

`到 B50 的总思考量 = B50 × 每步平均思考 token`。

1. **每步思考量随深度变**，这里用的是 run 内平均。若某模型在深处想得更多，它会被低估。
2. **思考 token 不是全部成本** —— 提示 token 在绝对量上通常更大（实测 `gpt-5.1` 每步
   9,222 提示 token 对 487 思考 token）。所以同时报提示侧。
3. **只在同一个 effort 设定下可比。** 换 effort 会同时移动两个轴。
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# 发布网格只有一处定义（三份副本曾经并存，改一处漏两处不会有任何提示）
from eval.analysis.grid import GRID  # noqa: E402

MIN_RUNS = 12


def load(patterns: list[str]) -> list[dict]:
    rows = []
    for pat in patterns:
        for path in sorted(glob.glob(pat)):
            for line in open(path):
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                dom = r.get("domain")
                if (dom in GRID and r.get("cell") == GRID[dom][0]
                        and str(r.get("arm", "")).startswith("minf")):
                    rows.append(r)
    return rows


def per_cell(rows: list[dict]) -> dict:
    """按 (域, 模型) 去重后算 q / B50 / 每步 token。**按 run_key 去重** ——
    同一条 run 可能同时出现在批次目录和汇总文件里，重复计数会让区间假性收窄。"""
    g: dict[tuple[str, str], dict] = collections.defaultdict(dict)
    for r in rows:
        g[(r["domain"], r["model"])][r.get("run_key") or f"{r.get('instance_id')}|{r.get('rep')}"] = r
    out = {}
    for key, byrun in g.items():
        v = list(byrun.values())
        if len(v) < MIN_RUNS:
            continue
        ev = sum(1 for r in v if r.get("first_dev") is not None)
        risk = sum((r["first_dev"] if r.get("first_dev") is not None else len(r["step_ok"]))
                   for r in v)
        steps = sum(len(r["step_ok"]) for r in v)
        if not (risk and steps and ev):
            continue
        q = ev / risk
        think = sum((r.get("usage") or {}).get("reasoning_tok", 0) for r in v) / steps
        prompt = sum((r.get("usage") or {}).get("prompt_tok", 0) for r in v) / steps
        b50 = math.log(2) / q
        out[key] = {
            # B50 超出窗口时它是**外推**，不是观测。乘上 token/步 会把外推的不确定度也乘进去，
            # 所以标出来：`gpt-5.1` 在 codetrace 上 81% 的 run 跑满 200 步没断，B50=678 是外推的。
            "extrapolated": b50 > GRID[key[0]][1],
            "runs": len(v), "q": q, "b50": b50,
            "think_per_step": think, "prompt_per_step": prompt,
            "think_to_b50": math.log(2) / q * think,
            "prompt_to_b50": math.log(2) / q * prompt,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--metric", default="think", choices=["think", "prompt"],
                    help="按思考 token 还是提示 token 算单价")
    a = ap.parse_args()

    data = per_cell(load(a.results))
    if not data:
        raise SystemExit("发布网格上没有足够数据。")
    tok = "think" if a.metric == "think" else "prompt"
    print(f"地平线的算力单价（按 {'思考' if tok=='think' else '提示'} token）\n")
    print(f"{'域':10s}{'模型':14s}{'条':>4s}{'B50':>7s}{'tok/步':>8s}{'到B50':>10s}{'相对最省':>9s}"
          "   （B50 带 * = 超出窗口、是外推值）")
    flips = []
    for dom in GRID:
        cells = {m: v for (d, m), v in data.items() if d == dom}
        if len(cells) < 2:
            continue
        best_cost = min(v[f"{tok}_to_b50"] for v in cells.values())
        best_b50 = max(v["b50"] for v in cells.values())
        for m, v in sorted(cells.items(), key=lambda kv: kv[1][f"{tok}_to_b50"]):
            mark = "*" if v["extrapolated"] else " "
            print(f"{dom:10s}{m:14s}{v['runs']:4d}{v['b50']:6.0f}{mark}"
                  f"{v[f'{tok}_per_step']:8.0f}{v[f'{tok}_to_b50']/1000:9.1f}k"
                  f"{v[f'{tok}_to_b50']/best_cost:9.2f}×")
        # 「步数最长」与「算力最省」是不是同一个模型？不是就是一次次序反转。
        by_steps = max(cells.items(), key=lambda kv: kv[1]["b50"])[0]
        by_cost = min(cells.items(), key=lambda kv: kv[1][f"{tok}_to_b50"])[0]
        if by_steps != by_cost:
            flips.append((dom, by_steps, by_cost,
                          cells[by_steps][f"{tok}_to_b50"] / cells[by_cost][f"{tok}_to_b50"],
                          cells[by_steps]["extrapolated"]))
        print()

    print("=== 「走得最远」与「最省算力」不是同一个模型的域 ===")
    if not flips:
        print("  无 —— 两个指标给出同一个赢家。")
    for dom, s, c, ratio, ext in flips:
        note = "  ⚠️ 前者的 B50 是外推的，这个倍数不可直接引用" if ext else ""
        print(f"  {dom:10s} 步数最长 {s:14s} / 算力最省 {c:14s}"
              f"（前者贵 {ratio:.1f}×）{note}")
    print("\n⚠️ 三个限制见本文件头部：每步思考量随深度变（这里用 run 内平均）、"
          "思考 token 不是全部成本、只在同一 effort 设定下可比。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
