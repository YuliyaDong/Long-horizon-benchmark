#!/usr/bin/env python3
"""生成 README / 论文用图。所有图都由**真实题库实例**渲染，不画示意图。

  python scripts/make_figures.py          # 全部
  python scripts/make_figures.py overview # 只出总览图

产出到 doc/figures/：
  task-overview.png       八个域的任务总览（按大类分组，每格一个真实实例）
  difficulty-scaling.png  三级难度的每步工作量（实测）
  mechanism-effect.png    机制叠加对每步准确率的影响（实测）
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, patches

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from task_generator.core import registry  # noqa: E402
from task_generator.core.driver import load_instances, rollout  # noqa: E402
from task_generator.core.interfaces import Knobs, RuleSpec  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "doc" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# 中文标签需要 CJK 字体；本机有 WenQuanYi Zen Hei
for name in ("DejaVu Sans",):  # 图内全英文，无需 CJK 字体
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
MONO = "DejaVu Sans Mono"

# Category -> colour (matches the domain grouping in the proposal)
GROUPS = {
    "Grid (global recompute)": ("#2E5E8A", ["life", "mines"]),
    "Board games (implicit consequences)": ("#8A5A2E", ["othello", "weiqi"]),
    "Production-isomorphic": ("#2E7A55", ["ledger", "filesys", "codetrace"]),
    "Theory anchor": ("#6B3E8A", ["s5perm"]),
}
TITLES = {
    "life": ("Game of Life", "step = one generation (synchronous update)"),
    "mines": ("Minesweeper", "step = one click (flood-fill cascade)"),
    "othello": ("Othello", "step = k plies (ray flips)"),
    "weiqi": ("Go", "step = k plies (capture cascades)"),
    "ledger": ("Ledger", "step = one multi-leg transaction"),
    "filesys": ("Mini filesystem", "step = one command (recursive reach)"),
    "codetrace": ("Code execution", "step = one statement (multiple sub-ops)"),
    "s5perm": ("S5 permutation kernel", "step = compose permutations in k blocks"),
}


def pick(cat: str, cell: str | None = None, steps: int = 12):
    """取该域该格的第一个实例，滚到第 steps 步——第 1 步往往是空盘，看不出任务形态。"""
    cell = cell or f"w2s{registry.CANONICAL_STEPS[cat]}"
    want = registry.cell_knobs(cat, cell)
    ins = [
        d for d in load_instances(cat)
        if d["knobs"]["steps_max"] == want.steps_max and d["knobs"]["state_width"] == want.state_width
    ] or load_instances(cat)
    d = ins[0]
    gen = registry.get(cat)
    sysm = gen.build(d["seed"], Knobs(**d["knobs"]), RuleSpec(**d["rule"]))
    n = min(steps, d["steps"])
    states, _, _ = rollout(sysm, d.get("actions"), n)
    return sysm, states, d


# ---------------------------------------------------------------- 各域画法
def draw_grid(ax, rows, colors, gridline=False):
    n_r, n_c = len(rows), len(rows[0])
    for r in range(n_r):
        for c in range(n_c):
            v = rows[r][c]
            ax.add_patch(patches.Rectangle((c, n_r - 1 - r), 1, 1,
                                           facecolor=colors.get(v, "#ffffff"),
                                           edgecolor="#c8c8c8", linewidth=0.4))
    if gridline:
        for i in range(n_r + 1):
            ax.plot([0, n_c], [i, i], color="#999", lw=0.4)
    ax.set_xlim(0, n_c)
    ax.set_ylim(0, n_r)


def draw_stones(ax, board, radius=0.36):
    n = len(board)
    ax.add_patch(patches.Rectangle((0, 0), n, n, facecolor="#E8CE93", edgecolor="none"))
    for i in range(n):
        ax.plot([0.5, n - 0.5], [i + 0.5, i + 0.5], color="#8B6B3A", lw=0.5)
        ax.plot([i + 0.5, i + 0.5], [0.5, n - 0.5], color="#8B6B3A", lw=0.5)
    for r in range(n):
        for c in range(n):
            v = board[r][c]
            if v:
                ax.add_patch(patches.Circle((c + 0.5, n - 1 - r + 0.5), radius,
                                            facecolor="#1b1b1b" if v == 1 else "#fbfbfb",
                                            edgecolor="#333", lw=0.5, zorder=3))
    ax.set_xlim(0, n)
    ax.set_ylim(0, n)


def draw_text(ax, text, size=6.0):
    ax.text(0.02, 0.98, text, va="top", ha="left", family=MONO, fontsize=size,
            transform=ax.transAxes, linespacing=1.25)


def panel(ax, cat):
    sysm, states, d = pick(cat)
    s = states[-1]
    if cat == "life":
        draw_grid(ax, s, {0: "#F3F5F7", 1: "#2E5E8A"})
    elif cat == "mines":
        rows = [[1 if v else 0 for v in row] for row in s["rev"]]
        draw_grid(ax, rows, {0: "#454A50", 1: "#EDF2F6"})
        n_r, n_c = len(rows), len(rows[0])
        for r in range(n_r):
            for c in range(n_c):
                if s["rev"][r][c]:
                    k = sysm.count(r, c)
                    if k:
                        ax.text(c + 0.5, n_r - 1 - r + 0.5, str(k), ha="center", va="center",
                                fontsize=5.6, family=MONO, color="#1F4E79")
    elif cat in ("othello", "weiqi"):
        draw_stones(ax, s["b"])
    elif cat == "ledger":
        order = [a for a in ["world"] + sysm.accounts]
        vals = [s["bal"][a] for a in order]
        ax.barh(range(len(order)), vals, color="#2E7A55", height=0.62)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(order, fontsize=5.5, family=MONO)
        ax.invert_yaxis()
        ax.tick_params(axis="x", labelsize=5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.text(0.99, 0.03, f"fees={s['fees']}", transform=ax.transAxes,
                ha="right", fontsize=5.5, family=MONO, color="#555")
        return
    elif cat == "filesys":
        lines = sysm.render(s).splitlines()[:14]
        draw_text(ax, "\n".join(lines), 5.2)
    elif cat == "codetrace":
        txt = "variables\n" + "\n".join(
            f"  {k} = {s['env'][k]}" for k in sysm.vars
        ) + "\n\nnext statement\n  " + sysm.render_action(d["actions"][12])[:44]
        draw_text(ax, txt, 6.4)
    elif cat == "s5perm":
        rows = "\n".join(
            f"  block {i+1}:  " + " ".join("ABCDE"[v] for v in blk)
            for i, blk in enumerate(s["perm"])
        )
        draw_text(ax, "5-permutation blocks\n" + rows, 7.0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def fig_overview():
    fig = plt.figure(figsize=(13.2, 7.0))
    gs = fig.add_gridspec(2, 4, hspace=0.40, wspace=0.22,
                          left=0.03, right=0.985, top=0.88, bottom=0.10)
    order = [c for _g, (_col, cats) in GROUPS.items() for c in cats]
    colmap = {c: col for _g, (col, cats) in GROUPS.items() for c in cats}
    for i, cat in enumerate(order):
        ax = fig.add_subplot(gs[i // 4, i % 4])
        panel(ax, cat)
        name, step = TITLES[cat]
        ax.set_title(name, fontsize=10.5, color=colmap[cat], pad=14, fontweight="bold")
        ax.text(0.5, 1.015, step, transform=ax.transAxes, ha="center",
                va="bottom", fontsize=7.2, color="#555")
    fig.suptitle(
        "LHEF task suite: 8 deterministic simulators, 3 difficulty levels, 6 dynamic mechanisms",
        fontsize=15, y=0.975, fontweight="bold")
    handles = [patches.Patch(facecolor=col, label=g) for g, (col, _c) in GROUPS.items()]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.005),
               ncol=4, frameon=False, fontsize=10)
    out = FIG / "task-overview.png"
    fig.savefig(out, dpi=190)
    plt.close(fig)
    print(f"-> {out}")


def fig_difficulty():
    cats = list(registry.DOMAINS)
    levels = ["w1", "w2", "w3"]  # 每步工作量档位
    data = {lv: [] for lv in levels}
    for c in cats:
        per = {lv: [] for lv in levels}
        for d in load_instances(c):
            k = d["knobs"]
            for lv in levels:
                steps_c = registry.CANONICAL_STEPS[c]
                cc = registry.cell_knobs(c, f"{lv}s{steps_c}")
                if cc.steps_max == k["steps_max"] and cc.state_width == k["state_width"]:
                    per[lv].append(d["measured"]["mean_changed_fields"])
        for lv in levels:
            data[lv].append(sum(per[lv]) / len(per[lv]) if per[lv] else 0.0)
    fig, ax = plt.subplots(figsize=(10.5, 3.9))
    w, xs = 0.26, range(len(cats))
    cols = {"w1": "#9EC5E8", "w2": "#4E88BF", "w3": "#1F4E79"}
    labels = {"w1": "w1 (light)", "w2": "w2 (medium)", "w3": "w3 (heavy)"}
    for i, lv in enumerate(levels):
        ax.bar([x + (i - 1) * w for x in xs], data[lv], w, label=labels[lv], color=cols[lv])
    ax.set_xticks(list(xs))
    ax.set_xticklabels(cats, fontsize=8.5, rotation=12)
    ax.set_ylabel("changed fields per step (measured)", fontsize=9)
    ax.set_yscale("log")
    ax.set_title("Difficulty ladder: every level is defined by per-step work, step count held fixed",
                 fontsize=11.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    out = FIG / "difficulty-scaling.png"
    fig.savefig(out, dpi=190)
    plt.close(fig)
    print(f"-> {out}")


def fig_mechanism():
    """机制叠加的实测效果（数据来自 results/runs-dyn.jsonl）。"""
    src = ROOT / "results" / "runs-dyn2.jsonl"
    if not src.exists():
        print("跳过 mechanism 图：缺 results/runs-dyn.jsonl")
        return
    agg: dict[tuple[str, str], list[int]] = {}
    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        cell = r.get("cell") or "?"
        key = (r["config"]["model"], cell)
        pf = set(r.get("parse_fail") or [])
        graded = [ok for i, ok in enumerate(r["step_ok"], 1) if i not in pf]
        a = agg.setdefault(key, [0, 0])
        a[0] += sum(graded)
        a[1] += len(graded)
    # 旧数据里的 cell 标签是改名前的；新旧都接受
    cells = [("medium", "w2s24"), ("medium_defer", "w2s24+defer"),
             ("medium_undo", "w2s24+undo"), ("medium_repeat", "w2s24+loop")]
    labels = ["sequential", "deferred effects", "rollback", "loop"]
    models = sorted({k[0] for k in agg})
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    w = 0.36
    for i, m in enumerate(models):
        ys = []
        for old, new in cells:
            key = (m, old) if (m, old) in agg else (m, new)
            ys.append((agg[key][0] / agg[key][1]) if key in agg and agg[key][1] else 0)
        ax.bar([x + (i - 0.5) * w for x in range(len(cells))], ys, w, label=m,
               color=["#1F4E79", "#C0703A"][i % 2])
        for x, y in zip(range(len(cells)), ys):
            ax.text(x + (i - 0.5) * w, y + 0.02, f"{y:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("per-step accuracy", fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_title("Dynamic mechanisms vs. per-step work as a difficulty axis (ledger, matched knobs)",
                 fontsize=11.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    out = FIG / "mechanism-effect.png"
    fig.savefig(out, dpi=190)
    plt.close(fig)
    print(f"-> {out}")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "overview"):
        fig_overview()
    if which in ("all", "difficulty"):
        fig_difficulty()
    if which in ("all", "mechanism"):
        fig_mechanism()
