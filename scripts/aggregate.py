#!/usr/bin/env python3
"""跨域聚合：**比较点必须按域锚定**，否则平均没有功效。

  python scripts/aggregate.py --results "results/breakage*.jsonl" --models gpt-5.4 gpt-5.5 gpt-5.6-sol

## 为什么不能在同一个 k 上平均

在固定 `k=40` 上平均八个域的 `S(k)`，三个模型的区间**全部重叠** —— 连 `gpt-5.5` 对
`gpt-5.4` 都分不开，而它们在 `life` 上是 0.62 对 0.04（15 倍）。

方差分解说明了原因：

| 方差来源 | 统一 k=40 | 单参照锚定 | **多模型均值锚定** |
|---|---:|---:|---:|
| 域 | **67%** | 52% | **5%** |
| 模型 | 5% | 11% | **32%** |
| 交互（域×模型） | 28% | 38% | 63% |

固定 k 时**域主效应是模型效应的 14 倍** —— 你要测的量比背景变异小一个数量级，
八个点上平均它，标准误必然吞掉差异。这不是「该不该平均」的方法论主张，是**它没有功效**。

## 锚定方式：为什么不用单个参照模型

先按「参照模型在此处 S=0.6」选 k*，域效应只从 67% 降到 52%。原因是**这给了参照模型特权**：
`weiqi` 上参照活得久，于是 k*=138，而在第 138 步另两个模型早断了（0.04 / 0.14）——
参照特别强的域会得到很深的比较点，别人都显得差。

改成「**面板全体的平均 S(k*) ≈ 0.5**」之后域效应降到 5%，模型效应升到 32%。
这时 `gpt-5.4` 与两个更新的模型区间分离（差 0.27–0.29），`gpt-5.5` 与 `gpt-5.6-sol` 打平。

## 两个必须一起报的限制

1. **聚合值依赖面板成员。** k* 由参与比较的模型集合决定，加一个模型会改变 k*，
   于是所有数字都变。⇒ 这是**面板内的相对量，不是绝对分数**，不能跨报告比较。
2. **交互仍占 63%，是模型主效应的 1.9 倍。** 即「哪个模型在哪个域上更强」仍然比
   「哪个模型整体更强」大约两倍。⇒ 聚合值**不能替代逐域报告**，只能作为它的摘要。
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# 发布网格只有一处定义（三份副本曾经并存，改一处漏两处不会有任何提示）
from eval.analysis.grid import GRID  # noqa: E402

MIN_RUNS = 12
MIN_AT_RISK = 10        # 某个 k 上少于这么多条可用观测就不取那个 k


def load(patterns: list[str]) -> dict:
    """按 (域, 模型) 收 run，按 run_key 去重。"""
    g: dict[tuple[str, str], dict] = collections.defaultdict(dict)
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
                    key = r.get("run_key") or f"{r.get('instance_id')}|{r.get('rep')}"
                    g[(dom, r.get("model"))][key] = r
    return g


def by_instance(runs: list[dict], k: int) -> dict[str, list[int]]:
    """`{实例: [该实例各 run 在第 k 步是否仍未出错]}`。

    右删失正确处理：观测不足 k 步且没出错的 run **不计入**（我们不知道它在 k 步会怎样），
    而出错在 k 步之后的 run 计为存活。
    """
    out: dict[str, list[int]] = collections.defaultdict(list)
    for r in runs:
        fd, obs = r.get("first_dev"), len(r["step_ok"])
        if fd is not None:
            out[str(r.get("instance_id"))].append(1 if fd > k else 0)
        elif obs >= k:
            out[str(r.get("instance_id"))].append(1)
    return out


def anchor(g: dict, models: list[str], target: float) -> dict[str, int]:
    """给每个域挑 k*，使**面板全体**的平均 S(k*) 最接近 target。

    用全体而不是单个参照模型：参照锚定会把 k* 推到参照的强项深处，
    实测让域主效应只从 67% 降到 52%（用全体则降到 5%）。
    """
    ks = {}
    for dom, (_cell, win) in GRID.items():
        runs = {m: list(g.get((dom, m), {}).values()) for m in models}
        if any(len(runs[m]) < MIN_RUNS for m in models):
            continue
        best = None
        for k in range(2, win + 1):
            vals = []
            for m in models:
                flat = [x for l in by_instance(runs[m], k).values() for x in l]
                if len(flat) < MIN_AT_RISK:
                    vals = None
                    break
                vals.append(float(np.mean(flat)))
            if vals is None:
                continue
            mu = float(np.mean(vals))
            if best is None or abs(mu - target) < abs(best[1] - target):
                best = (k, mu)
        if best:
            ks[dom] = best[0]
    return ks


def decompose(A: np.ndarray) -> dict[str, float]:
    """S(k*) 矩阵（域 × 模型）的二因素方差分解，按占总方差的比例返回。"""
    grand = A.mean()
    dom = A.mean(axis=1) - grand
    mod = A.mean(axis=0) - grand
    res = A - grand - dom[:, None] - mod[None, :]
    tot = A.var() or 1.0
    return {"域": dom.var() / tot, "模型": mod.var() / tot, "交互": res.var() / tot,
            "交互/模型": res.var() / (mod.var() or 1e-12)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--models", nargs="+", required=True,
                    help="参与聚合的模型；⚠️ k* 由这个集合决定，换集合数字会变")
    ap.add_argument("--target", type=float, default=0.5,
                    help="锚定目标：面板平均 S(k*) 取这个值附近")
    ap.add_argument("--fixed-k", type=int, default=None,
                    help="对照用：在固定 k 上平均（会看到没有功效）")
    a = ap.parse_args()

    g = load(a.results)
    ks = ({d: a.fixed_k for d in GRID if all(len(g.get((d, m), {})) >= MIN_RUNS for m in a.models)}
          if a.fixed_k else anchor(g, a.models, a.target))
    if not ks:
        raise SystemExit("没有域同时有全部模型的足够数据。")

    inst = {m: {d: by_instance(list(g[(d, m)].values()), ks[d]) for d in ks} for m in a.models}
    print(f"{'域':10s}{'k*':>5s}" + "".join(f"{m[-10:]:>12s}" for m in a.models))
    A = []
    for d in sorted(ks, key=lambda x: list(GRID).index(x)):
        row = [float(np.mean([x for l in inst[m][d].values() for x in l])) for m in a.models]
        A.append(row)
        print(f"{d:10s}{ks[d]:5d}" + "".join(f"{v:12.2f}" for v in row))
    A = np.array(A)

    print(f"\n方差分解（{'固定 k=' + str(a.fixed_k) if a.fixed_k else '按面板均值锚定'}）:")
    dec = decompose(A)
    for k in ("域", "模型", "交互"):
        print(f"  {k:6s}{dec[k]:>6.0%}")
    print(f"  交互 / 模型 = {dec['交互/模型']:.1f}×")
    if dec["域"] > 0.3:
        print("  ⚠️ 域主效应过大 —— 平均没有功效，见本文件头部")

    rng = np.random.default_rng(59)
    R = {}
    for m in a.models:
        doms = sorted(inst[m])
        draws = []
        for _ in range(6000):
            ds = rng.choice(doms, len(doms), replace=True)
            vals = []
            for d in ds:
                keys = list(inst[m][d])
                pick = [keys[j] for j in rng.integers(0, len(keys), len(keys))]
                vals.append(np.mean([x for kk in pick for x in inst[m][d][kk]]))
            draws.append(np.mean(vals))
        pt = float(np.mean([np.mean([x for l in inst[m][d].values() for x in l]) for d in doms]))
        R[m] = (pt, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)))

    print(f"\n跨域平均 S(k*)（bootstrap 同时重采样域与实例）:")
    order = sorted(R, key=lambda m: -R[m][0])
    for m in order:
        p, lo, hi = R[m]
        print(f"  {m:14s} {p:.3f}  95%CI [{lo:.3f}, {hi:.3f}]")
    print()
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            x, y = R[order[i]], R[order[j]]
            print(f"  {order[i]:14s} vs {order[j]:14s} 差 {x[0]-y[0]:+.3f}  "
                  f"{'✓ 区间分离' if x[1] > y[2] else '✗ 重叠'}")
    print("\n⚠️ 两个限制（详见本文件头部）：聚合值**依赖面板成员**（k* 由模型集合决定），"
          f"且交互占 {dec['交互']:.0%}、是模型主效应的 {dec['交互/模型']:.1f} 倍 —— "
          "聚合不能替代逐域报告。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
