#!/usr/bin/env python3
"""主结果图：**每个模型在发布网格上走多少步才断**（外加逐任务的附录图）。

  python scripts/main_figure.py --results results/breakage*.jsonl \
      --out doc/figures/main-result.png --appendix doc/figures/appendix-per-task.png

## 这张图报什么、不报什么

报的是 **B50**：生存曲线穿过 0.5 的步数，也就是「一半的 run 走到这里已经出过错」。
它是这个基准的头条数字，因为它的单位就是我们要卖的单位——**步**。

但它**不是比较模型用的统计量**，`breakage.py` 的 `COMPARE_AT` 那节已经写死了原因：
曲线在 0.5 附近一平，B50 的区间就炸开（实测 `life/w2s48` 上 5.5 是 30 [7,>48]、
5.6 是 15 [7,37]，毫无判别力），而固定步数处的 `S(k)` 是二项量、区间紧得多。
所以这张图**画 B50、但一切「谁更强」的判断留给附录的 S(k)**，图上也直接标出来。

## 三个必须在图上可见的坑

1. **步跨域不可比。** `life` 一步改 30–40 个字段、`weiqi` 一步改 2 个，而且每个域的档位是
   各自标定的。所以域间的 B50 高低**主要反映我们的标定选择**，不反映任务内在难度。
   跨域聚合只在「同一个域上比不同模型」这个意义下有意义 ⇒ 聚合用**相对同一参照模型的比值的几何平均**，
   不用 B50 的算术平均。
2. **生存曲线会交叉**（结论 C：S(20) 是 5.4 领先、S(75) 反过来，两端区间都不重叠）
   ⇒ 单个 B50 会把交叉抹平。图上标注，附录画整条曲线。
3. **窗口是有限的。** B50 落在窗口外时它是**下界**，不是估计值；图上用箭头画，不画点。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# 发布网格只有一处定义（三份副本曾经并存，改一处漏两处不会有任何提示）
from eval.analysis.grid import GRID  # noqa: E402

from scripts.breakage import b50_interval, breakpoint_at, observed, survival

# 发布网格：域 -> (格, 窗口)。见 README「发布网格」与 doc/conclusions-2026-08-07.md §V。
HIST_ARMS = ("minf-k1-rsnapshot",)      # 主图只用全历史臂：win8 是另一个任务（第十三条）
MIN_RUNS = 12                            # 少于这个数不画点——小样本读数骗过我三次


def load(paths: list[str]) -> list[dict]:
    rows = []
    for p in paths:
        for path in sorted(Path().glob(p)) or [Path(p)]:
            if not path.exists():
                continue
            for line in path.open():
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
    return rows


def grid_rows(rows: list[dict]) -> dict[tuple[str, str], list[dict]]:
    """按 (模型, 域) 分组，只留发布网格的格与全历史臂。**按 run_key 去重**——
    同一条 run 可能同时出现在批次目录和汇总文件里，重复计数会让区间假性收窄。"""
    out: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    for r in rows:
        dom = r.get("domain")
        if dom not in GRID or r.get("cell") != GRID[dom][0]:
            continue
        if str(r.get("arm", "")) not in HIST_ARMS:
            continue
        key = r.get("run_key") or f"{r.get('instance_id')}|{r.get('rep')}"
        out[(r.get("model"), dom)][key] = r
    return {k: list(v.values()) for k, v in out.items()}


def b50_of(runs: list[dict], horizon: int) -> tuple[float, float, float, bool]:
    """`(B50, 下界, 上界, 是否只是下界)`。B50 超出窗口时只能当下界读。"""
    recs = [observed(r, format_aware=False) for r in runs]
    by_inst: dict[str, list] = defaultdict(list)
    for r, rec in zip(runs, recs):
        by_inst[str(r.get("instance_id"))].append(rec)
    b50 = breakpoint_at(survival(recs, horizon), 0.5)
    lo, hi = b50_interval(by_inst, horizon)
    return b50, lo, hi, not np.isfinite(b50) or b50 >= horizon


def aggregate(per_task: dict[tuple[str, str], float], ref: str
              ) -> tuple[dict[str, float], list[str]]:
    """跨任务聚合 = **相对参照模型的 B50 比值的几何平均**，算在**共同覆盖的域**上。

    不取 B50 的算术平均：域间的绝对步数主要由各自的标定决定（`life` 窗口 48、
    `codetrace` 200），平均它们等于把我们的旋钮选择当成模型性质。比值的几何平均
    只用到「同一个域内两个模型差多少」，那一层才是模型的性质。

    ⚠️ **必须取交集。** 先前这里让每个模型在自己覆盖的域上算，于是图里会出现
    「gpt-5.4（2 个任务）」和「gpt-5.5（7 个任务）」两根并排的柱子——
    邀请读者做一个数据支持不了的比较。覆盖不同就只能在交集上比，
    交集小就把交集画在标题里让人看见，而不是各算各的。
    """
    # 取一个**完整方块**：所有入选模型都覆盖所有入选任务。全部模型的交集常常是空的
    # （只跑过一个域的模型会把它清零），所以按覆盖数从多到少贪心加模型，
    # 只要交集还剩 ≥3 个任务就加。参照模型必须在里面，否则比值没有基准。
    by_model = {m: {d for (mm, d) in per_task if mm == m} for m in {m for (m, _d) in per_task}}
    order = sorted(by_model, key=lambda m: (-len(by_model[m]), m))
    if ref in order:
        order.remove(ref)
        order.insert(0, ref)
    chosen, common = [], None
    for m in order:
        nxt = by_model[m] if common is None else (common & by_model[m])
        if len(nxt) >= 3:
            chosen.append(m)
            common = nxt
    common = sorted(common or [])
    if not common or len(chosen) < 2:
        return {}, []
    models = set(chosen)
    out = {}
    for model in models:
        ratios = [per_task[(model, d)] / per_task[(ref, d)]
                  for d in common if per_task.get((ref, d), 0) > 0]
        if ratios:
            out[model] = float(np.exp(np.mean(np.log(ratios))))
    return out, common


def render(data: dict, out_path: Path, ref: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "DejaVu Sans"
    doms = [d for d in GRID if any((m, d) in data for m in {k[0] for k in data})]
    models = sorted({m for (m, _d) in data})
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [3.2, 1]})
    palette = plt.get_cmap("tab10")
    off = np.linspace(-0.15, 0.15, max(len(models), 2))

    for i, model in enumerate(models):
        xs, ys, los, his, arrows = [], [], [], [], []
        for j, d in enumerate(doms):
            if (model, d) not in data:
                continue
            b50, lo, hi, bound = data[(model, d)]
            x = j + off[i]
            if bound:
                arrows.append((x, GRID[d][1]))
                continue
            xs.append(x); ys.append(b50)
            los.append(max(b50 - lo, 0)); his.append(max(hi - b50, 0))
        c = palette(i % 10)
        if xs:
            ax.errorbar(xs, ys, yerr=[los, his], fmt="o", color=c, ms=6, lw=1.4,
                        capsize=3, label=model)
        elif arrows:
            # 只有箭头（每个任务的 B50 都在窗口外）的模型也必须进图例。
            # 先前只在 `xs` 非空时给 label，于是 `gpt-5.1` —— 唯一一个 200 步内多半不断的
            # 模型 —— 从图例里消失了，图上最好的那个反而看不见。
            ax.plot([], [], "^", color=c, ms=7, label=f"{model} (all > window)")
        for x, h in arrows:      # B50 在窗口外：只能当下界，画箭头不画点
            ax.annotate("", xy=(x, h * 1.35), xytext=(x, h * 0.92),
                        arrowprops=dict(arrowstyle="-|>", color=c, lw=1.4))

    for j, d in enumerate(doms):   # 每个域的窗口：B50 不可能超过它
        ax.hlines(GRID[d][1], j - 0.36, j + 0.36, color="0.6", lw=1.2, ls=":")
    # 箭头画在窗口线之上，若不抬高 y 轴上限就会被裁掉 —— 那样图例里有条目、图上没有东西，
    # 和先前「箭头模型不进图例」是同一类缺陷（最好的模型反而看不见）。
    ax.set_xticks(range(len(doms)))
    ax.set_xticklabels(doms, fontsize=8.5, rotation=18, ha="right")
    ax.set_yscale("log")
    # 抬高上限，否则窗口线之上的箭头会被裁掉 —— 图例里有条目、图上没有东西。
    # ⚠️ 必须放在 set_yscale("log") **之后**：在线性轴上设的界切到对数会被夹坏
    # （只给 top 更糟，bottom 被重置，数据全挤到顶部）。
    ax.set_ylim(min(v[0] for v in data.values() if v[0] == v[0]) * 0.6,
                max(GRID[d][1] for d in doms) * 1.9)
    ax.set_ylabel("B50 — steps until half the runs have erred", fontsize=9)
    ax.set_title("Reliable execution horizon per task (dotted = window; arrow = beyond it)",
                 fontsize=10)
    ax.grid(alpha=0.25, lw=0.5, axis="y")
    ax.legend(fontsize=7.5, frameon=False, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, -0.16))

    agg, common = aggregate({k: v[0] for k, v in data.items() if not v[3]}, ref)
    if agg:
        ms = sorted(agg, key=lambda m: -agg[m])
        ax2.barh(range(len(ms)), [agg[m] for m in ms],
                 color=[palette(models.index(m) % 10) for m in ms], height=0.55)
        ax2.axvline(1.0, color="0.4", lw=1, ls="--")
        ax2.set_yticks(range(len(ms)))
        ax2.set_yticklabels(ms, fontsize=8)
        ax2.set_xlabel(f"geometric mean of B50 ratio vs {ref}", fontsize=8.5)
        ax2.set_title(f"Aggregate over {len(common)} task(s) × {len(ms)} models\n"
                      + ", ".join(common), fontsize=8)
    else:
        ax2.text(0.5, 0.5, "no task is covered\nby every model", ha="center", va="center",
                 fontsize=9, color="0.4", transform=ax2.transAxes)
        ax2.set_title("Cross-task aggregate", fontsize=10)
    ax2.grid(alpha=0.25, lw=0.5, axis="x")

    fig.text(0.005, 0.008,
             "Steps are not comparable across tasks (per-task tiers are calibrated separately), "
             "so the aggregate uses within-task ratios, not a mean of B50.\n"
             "Survival curves cross, so no ordering holds at every horizon — "
             "model comparisons use S(k) at fixed steps; see the appendix.",
             fontsize=7, color="0.35")
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    print(f"-> {out_path}")


def render_appendix(groups: dict, out_path: Path) -> None:
    """附录：逐任务的完整生存曲线。主图的单个 B50 抹平了交叉，这里必须看得见整条。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "DejaVu Sans"
    doms = [d for d in GRID if any(k[1] == d for k in groups)]
    models = sorted({m for (m, _d) in groups})
    ncol = 4
    nrow = int(np.ceil(len(doms) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 2.5 * nrow), squeeze=False)
    palette = plt.get_cmap("tab10")
    for k, d in enumerate(doms):
        ax = axes[k // ncol][k % ncol]
        horizon = GRID[d][1]
        for i, model in enumerate(models):
            runs = groups.get((model, d))
            if not runs or len(runs) < MIN_RUNS:
                continue
            recs = [observed(r, format_aware=False) for r in runs]
            s = survival(recs, horizon)
            ax.step(range(len(s)), s, where="post", lw=1.5,
                    color=palette(models.index(model) % 10), label=f"{model} (n={len(runs)})")
        ax.set_ylim(0, 1.02)
        ax.set_title(f"{d}/{GRID[d][0]}", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.22, lw=0.4)
        ax.axhline(0.5, color="0.6", lw=0.8, ls=":")
        ax.legend(fontsize=6, frameon=False)
    for k in range(len(doms), nrow * ncol):
        axes[k // ncol][k % ncol].axis("off")
    axes[0][0].set_ylabel("S(k)", fontsize=8)
    fig.suptitle("Per-task survival curves (dotted line = B50 crossing)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    print(f"-> {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--out", default="doc/figures/main-result.png")
    ap.add_argument("--appendix", default="doc/figures/appendix-per-task.png")
    ap.add_argument("--ref", default="gpt-5.5", help="聚合的参照模型")
    a = ap.parse_args()

    groups = grid_rows(load(a.results))
    if not groups:
        raise SystemExit("发布网格上没有数据。检查 --results 与 GRID 里的格名是否一致。")

    data = {}
    print(f"{'模型':14s}{'域':11s}{'条':>5s}{'B50':>7s}{'95% 区间':>16s}")
    for (model, dom), runs in sorted(groups.items()):
        if len(runs) < MIN_RUNS:
            print(f"{model:14s}{dom:11s}{len(runs):5d}   —  少于 {MIN_RUNS} 条，跳过")
            continue
        b50, lo, hi, bound = b50_of(runs, GRID[dom][1])
        data[(model, dom)] = (b50, lo, hi, bound)
        shown = f">{GRID[dom][1]}" if bound else f"{b50:.0f}"
        print(f"{model:14s}{dom:11s}{len(runs):5d}{shown:>7s}"
              f"{f'[{lo:.0f}, {hi:.0f}]':>16s}")

    covered = {m: sum(1 for (mm, _d) in data if mm == m) for m in {k[0] for k in data}}
    print("\n各模型覆盖的域数:", dict(sorted(covered.items(), key=lambda x: -x[1])))
    if max(covered.values()) < len(GRID):
        print(f"⚠️ 没有模型覆盖全部 {len(GRID)} 个域 —— 聚合只在共同覆盖的域上算，"
              "而且**不同模型的聚合基于不同的域子集时不可直接比较**。")

    render(data, Path(a.out), a.ref)
    render_appendix(groups, Path(a.appendix))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
