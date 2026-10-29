#!/usr/bin/env python3
r"""上下文变长**本身**会不会让单步准确率下降？—— `hist.oracle` 臂的高功效读法。

  python scripts/length_effect.py --results results/breakage-gpt-v12.jsonl

## 为什么要单独一个脚本

`hist` 臂里，深度与「历史里累积的自身错误」绑在一起，而且首错是吸收态，所以一条 run 只提供
**一个**事件。`win8` 已经证明「递增需要一段长的可见历史」（m 从 1.80 掉到 1.20，
LR=7.49、p=0.0062），但它同时去掉了两件事：上下文变长、以及能看见自己更早的错误。

`hist.oracle` 补上缺的那一格：**全历史（上下文照样变长、自己的错也在历史里）+ 每步 oracle
订正状态**，所以误差不传播。于是

- 若它的单步准确率随深度下降 ⇒ **上下文变长本身**就会让模型更容易错
- 若不随深度下降 ⇒ `hist` 的递增需要误差**传播**参与，不是纯长度效应

而且因为状态被订正，**首错之后的步仍然是有效观测** —— 60 条 run × 150 步 ≈ 9,000 个步级
观测，功效远高于 60 个首错事件。这就是这个臂值得单独分析的原因。

## 估计量

逐步的二元结果对 `log(深度)` 做逻辑回归，**按 run 聚类**做 bootstrap（同一条 run 的相邻步
不独立：同一个实例、同一段历史）。报的是 log(深度) 的系数：>0 表示越深越准（不太可能），
<0 表示越深越差。

⚠️ 只能用 `oracle_correct` 的臂。别的臂首错之后状态已经错了，后续步测的是「带着错误状态
还能不能算对」，与本问题无关。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.breakage import load

ORACLE_ARMS = ("minf-k1-rsnapshot-oracle", "m1-k1-rsnapshot-oracle")


def per_step_table(runs: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(深度, 是否答对, run 编号)` 三个等长数组，跳过格式失败步。"""
    depth, ok, grp = [], [], []
    for g, r in enumerate(runs):
        pf = set(r.get("parse_fail") or [])
        for t, good in enumerate(r["step_ok"], start=1):
            if t in pf:            # 格式失败步不是执行错误，按未评估跳过
                continue
            depth.append(t)
            ok.append(1 if good else 0)
            grp.append(g)
    return np.array(depth, float), np.array(ok, float), np.array(grp)


def fit_logit(x: np.ndarray, y: np.ndarray, iters: int = 60) -> np.ndarray:
    X = np.column_stack([np.ones_like(x), np.log(x)])
    b = np.zeros(2)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-X @ b))
        w = np.clip(p * (1 - p), 1e-9, None)
        H = X.T @ (X * w[:, None]) + 1e-9 * np.eye(2)
        b = b + np.linalg.solve(H, X.T @ (y - p))
    return b


def cluster_ci(x, y, grp, n: int = 400, seed: int = 5) -> tuple[float, float, float]:
    """log(深度) 系数的点估计与按 **run** 聚类重采样的 95% 区间。"""
    b = fit_logit(x, y)
    rng = np.random.default_rng(seed)
    ids = np.unique(grp)
    idx = {g: np.nonzero(grp == g)[0] for g in ids}
    draws = []
    for _ in range(n):
        pick = rng.choice(ids, size=len(ids), replace=True)
        sel = np.concatenate([idx[g] for g in pick])
        try:
            draws.append(fit_logit(x[sel], y[sel])[1])
        except np.linalg.LinAlgError:
            continue
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(b[1]), float(lo), float(hi)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--bins", default="1-12,13-37,38-75,76-150")
    ap.add_argument("--out", default=None,
                    help="画「单步准确率 vs 深度」按臂分线；这是长度效应最直观的一张图")
    a = ap.parse_args()

    rows = load(a.results)
    oracle = [r for r in rows if str(r.get("arm", "")).endswith("-oracle")]
    if not oracle:
        arms = sorted({r.get("arm") for r in rows})
        raise SystemExit(f"没有 oracle 臂的数据（本文件里的臂：{arms}）。\n"
                         "只有 oracle 臂能用：别的臂首错之后状态已错，后续步测的是别的东西。")

    print(f"oracle 臂 {len(oracle)} 条 run")
    series: list = []
    # 臂必须进键：两个 oracle 臂（全上下文 / 8 步窗口）是这张对照的两条线，并成一组就没得比
    keys = sorted({(r["model"], f"{r['domain']}/{r.get('cell')}", str(r.get("arm"))) for r in oracle})
    for key in keys:
        runs = [r for r in oracle
                if (r["model"], f"{r['domain']}/{r.get('cell')}", str(r.get("arm"))) == key]
        x, y, g = per_step_table(runs)
        if len(x) < 200:
            print(f"  {key[0]} {key[1]}: 步级观测只有 {len(x)} 个，太少，跳过")
            continue
        coef, lo, hi = cluster_ci(x, y, g)
        print(f"\n=== {key[0]}  {key[1]} ===")
        print(f"  {len(runs)} 条 run，{len(x)} 个步级观测，整体准确率 {y.mean():.4f}")
        print(f"  log(深度) 系数 = {coef:+.3f}  95%CI [{lo:+.3f}, {hi:+.3f}]"
              f"   （<0 = 越深越差）")
        # 判语必须区分「上下文无界」与「上下文有界」两种臂：同一句话在两者上的含义相反。
        # 无界臂衰减 = 有长度效应的候选；**有界臂**衰减才说明不是长度。
        bounded = arm_label(runs) != "full context"
        if hi < 0:
            verdict = ("**有界上下文下仍然衰减** ⇒ 不是长度效应，另有原因（订正累积？深处任务？）"
                       if bounded else "**上下文变长本身就让单步更容易错**")
        elif lo > 0:
            verdict = "越深越准（检查数据）"
        else:
            verdict = ("**有界上下文下衰减消失** ⇒ 与无界臂对照即可归因于长度"
                       if bounded else "**没有检出衰减**")
        print(f"  ⇒ {verdict}")
        print(f"\n  分箱的单步准确率（不依赖模型形式的对照）：")
        for seg in a.bins.split(","):
            lo_s, hi_s = (int(v) for v in seg.split("-"))
            m = (x >= lo_s) & (x <= hi_s)
            if m.any():
                print(f"    第 {seg:>8s} 步：{y[m].mean():.4f}   （{int(m.sum())} 个观测）")
        # 标签必须带**格**：同一个模型的 oracle run 可能分布在多个格上，而长度效应的
        # 强度按格差很多（gpt-5.5 全上下文实测 −2.18 / −0.77 / +0.18 三个值，分别来自
        # ledger 与两个 codetrace 格）。只写「模型 · 臂」会打印出三行一模一样的标签，
        # 读起来像同一个量测了三次不一致。
        series.append((f"{key[0]} · {key[1]} · {arm_label(runs)}", x, y, g))

    labels = {lab.split(" · ")[-1] for lab, *_ in series}
    if "full context" in labels and len(labels) >= 2:
        print("\n=== 联合判读（两个臂都是 oracle 订正，误差都不传播）===")
        print("  唯一的差别是**可见上下文的长度**。无界臂衰减、有界臂不衰减 ⇒ 驱动量是长度；")
        print("  两个臂都衰减 ⇒ 长度不是原因（要看订正累积或深处任务本身）。")
        # ⚠️ 只按标签排序。`sorted(series)` 在标签相同时会去比较后面的 numpy 数组，
        # 触发 elementwise 比较然后崩在形状不同上（两个模型 × 两个臂时必崩）。
        for lab, x, y, g in sorted(series, key=lambda t: t[0]):
            c, lo_, hi_ = cluster_ci(x, y, g)
            print(f"  {lab:52s} log(深度) {c:+.3f} [{lo_:+.3f}, {hi_:+.3f}]"
                  f"   整体准确率 {y.mean():.4f}")

    if a.out and series:
        render(series, Path(a.out), a.bins)
    return 0


def arm_label(runs: list[dict]) -> str:
    """臂的短名：`hist.oracle` / `win8.oracle`。图例要能一眼分出上下文是否有界。"""
    arm = str(runs[0].get("arm", ""))
    if arm.startswith("minf"):
        return "full context"
    if arm.startswith("mw8"):
        return "8-step window"
    if arm.startswith("m1"):
        return "no context"
    return arm


def render(series: list, out_path: Path, bins: str) -> None:
    """按臂画「单步准确率 vs 深度」。

    这张图是长度效应的全部内容：两条线都做了 oracle 订正（误差不传播），差别只在
    **可见上下文的长度**。若无界的那条往下走、有界的那条平，驱动量就是长度。
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "DejaVu Sans"
    edges = []
    for seg in bins.split(","):
        lo_s, hi_s = (int(v) for v in seg.split("-"))
        edges.append((lo_s, hi_s))
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    palette = plt.get_cmap("tab10")
    for i, (label, x, y, g) in enumerate(sorted(series)):
        mids, vals, los, his = [], [], [], []
        rng = np.random.default_rng(7)
        ids = np.unique(g)
        for lo_s, hi_s in edges:
            m = (x >= lo_s) & (x <= hi_s)
            if not m.any():
                continue
            mids.append((lo_s + hi_s) / 2)
            vals.append(y[m].mean())
            # 按 run 聚类的区间：同一条 run 的相邻步不独立
            draws = []
            for _ in range(300):
                pick = rng.choice(ids, size=len(ids), replace=True)
                sel = np.concatenate([np.nonzero((g == q) & m)[0] for q in pick])
                if sel.size:
                    draws.append(y[sel].mean())
            los.append(np.percentile(draws, 2.5))
            his.append(np.percentile(draws, 97.5))
        c = palette(i % 10)
        ax.plot(mids, vals, "o-", color=c, lw=1.8, ms=5, label=label)
        ax.fill_between(mids, los, his, color=c, alpha=0.15, lw=0)
    ax.set_xlabel("step (depth)", fontsize=9)
    ax.set_ylabel("per-step accuracy", fontsize=9)
    # 标题必须跟着**实际画了几条线**走：只有一条时它证明不了「只差上下文长度」这个对照，
    # 而一个断言了图上没有的对照的标题，本身就是过度声明。
    title = ("Errors cannot propagate in either arm — only context length differs"
             if len(series) >= 2 else
             "Per-step accuracy vs depth (oracle-corrected state: errors cannot propagate)")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    print(f"-> {out_path}")


if __name__ == "__main__":
    raise SystemExit(main())
