#!/usr/bin/env python3
"""核心命题的一张图：**断裂时已经吃进了多少上下文**。

  python scripts/context_figure.py --results "results/*.jsonl" \\
      --out doc/figures/context-at-breakage.png

主图（`scripts/main_figure.py`）画的是「走多少**步**」。这张画的是同一件事的另一个轴：
走到断裂点时，上下文里有多少 token。两张图合起来才是命题的完整形状 ——
**步数少**，而且断裂时**窗口几乎没被用到**。

## 口径：画的是**上下文长度**，不是累计花费

这两个量差两个数量级，混起来会把结论说反：

- **上下文长度**（这张图）= 断裂那一步的提示里有多少 token。全历史臂下提示长度随步数
  近似线性增长，`N` 步的均值 ≈ 第 `N/2` 步的长度 ⇒ **断裂步 ≈ 2 × 每步平均提示 token**。
- **累计花费**（`scripts/cprs.py` 的 `prompt_to_b50`）= 所有步的提示 token 之和，
  约按 `N²` 涨。跨域中位是 227k / 610k / 406k —— 那是账单，不是窗口占用。

我第一版画的正是后者，于是「断裂时窗口几乎没被用到」看起来像「吃掉了 60 万 token」。

**只画 B50 落在窗口内的格。** B50 外推的格说不了「断裂时」：`gpt-5.6-sol` 在 codetrace 上
B50=2399，它的上下文长度只说明「跑到 200 步尽头时」有多长，而它在那里根本没断。

## 这张图不做的事

它**不画**任何厂商宣称的窗口长度。那个数字不在本仓的测量范围内，写进图里就是把
外部宣传当数据。图给的是「断裂发生在 10³–10⁵ token 这个带上」，
「而窗口比它大两个数量级」这句话属于正文，由读者拿自己认可的窗口数去比。

⚠️ **中位数不是全域的性质**：`ledger`（64k–96k）与 `filesys`（55k）比中位高一个数量级，
因为它们每步的状态转储本身就大（ledger 是 24 个账户 × 49 个字段），少数步就吃满上下文。
在那两个域上「步数少」与「token 少」不再是同一句话。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.cprs import GRID, load, per_cell  # noqa: E402

MARKERS = {"gpt-5.4": "o", "gpt-5.5": "s", "gpt-5.6-sol": "^"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", default=["results/*.jsonl"])
    ap.add_argument("--models", nargs="+",
                    default=["gpt-5.4", "gpt-5.5", "gpt-5.6-sol"])
    ap.add_argument("--out", default="doc/figures/context-at-breakage.png")
    a = ap.parse_args()

    data = {k: v for k, v in per_cell(load(a.results)).items() if not v["extrapolated"]}
    doms = [d for d in GRID if any((d, m) in data for m in a.models)]
    if not doms:
        raise SystemExit("发布网格上没有数据。")

    # 图内文字一律英文：环境里只有 DejaVu Sans，中文会渲染成方框。
    # 文档与注释用中文，**图上不用** —— 与 scripts/main_figure.py 一致。
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    x = np.arange(len(doms), dtype=float)
    width = 0.26
    medians = {}
    for j, m in enumerate(a.models):
        xs, ys = [], []
        for i, d in enumerate(doms):
            v = data.get((d, m))
            if not v:
                continue
            xs.append(x[i] + (j - (len(a.models) - 1) / 2) * width)
            ys.append(2 * v["prompt_per_step"])
        if not xs:
            continue
        medians[m] = float(np.median(ys))
        col = f"C{j}"
        # 外推格已在 data 里被滤掉，所以这里没有「空心点」这一类 ——
        # 每个点都是 B50 在窗口内的实测格。
        ax.scatter(xs, ys, marker=MARKERS.get(m, "o"), s=64, color=col, zorder=3,
                   label=f"{m} — {len(xs)} tasks, median {medians[m]/1000:.0f}k")
        ax.axhline(medians[m], color=col, lw=0.9, ls=":", alpha=0.55)

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(doms, rotation=18, ha="right")
    ax.set_ylabel("context tokens at the B50 step", fontsize=9)
    ax.set_title("How much context is in play when execution breaks\n(cells whose B50 falls inside the window; dotted = per-model median)", fontsize=10)
    ax.grid(axis="y", alpha=0.25, which="both")
    ax.legend(fontsize=8, loc="upper left", framealpha=0.9, frameon=False)
    lo = min(2 * v["prompt_per_step"] for (d, m), v in data.items()
             if d in doms and m in a.models)
    hi = max(2 * v["prompt_per_step"] for (d, m), v in data.items()
             if d in doms and m in a.models)
    # ⚠️ 必须在 set_yscale 之后设范围：先设会被对数轴重新夹回去（主图上踩过）。
    ax.set_ylim(lo / 3, hi * 3)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print(f"-> {out}")
    for m, v in medians.items():
        xs = [2 * data[(d, m)]["prompt_per_step"] for d in doms if (d, m) in data]
        print(f"  {m:14s} {len(xs)} 个域  中位 {v/1000:6.1f}k token"
              f"   范围 {min(xs)/1000:.1f}k – {max(xs)/1000:.1f}k")
    print("⚠️ 线性增长假设下的估计；只含 B50 在窗口内的格。"
          "`ledger`/`filesys` 高出一个数量级（每步状态转储本身就大）——"
          "中位数不是全域的性质。图上不画任何宣称的窗口长度（见本文件头部）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
