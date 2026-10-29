#!/usr/bin/env python3
"""Long-horizon 断裂曲线：随步数增加，还有多少比例的 run 仍然全对。

  python scripts/breakage.py --results results/runs-*.jsonl --out results/breakage.png

这是论文那张图的生成器，也是配套指标的唯一来源。核心量：

    S(k) = P(前 k 步全对)          生存曲线
    B50  = 使 S(k) < 0.5 的最小 k   断裂点（= 非参 H@50）
    B90  = 使 S(k) < 0.9 的最小 k   早期断裂点

**为什么用生存曲线而不是「平均准确率」**：长程执行的失败是吸收态——第一次错之后状态就带着
错往下走，后面每步都判错。平均准确率会把「第 3 步就崩」和「第 40 步才崩」压成相近的数字，
而这两件事对使用者完全不同。生存曲线保留了「什么时候崩」这个信息，断裂点就是曲线穿过阈值的位置。

**为什么一条 run 就够**：规范 §5.1——run 跑到底、首偏后不停，于是「首次偏离步」一次性给出
所有前缀的全对率。不需要为每个 k 单独出题。

**区间按实例聚类**：同一实例的多次重复不是独立任务，bootstrap 必须重采样**实例**而不是 run，
否则区间会假窄。
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def prefix_of(run: dict, *, format_aware: bool) -> int:
    """这条 run 的全对前缀长度。

    `format_aware=True` 时把**格式失败步**当作「未评估」跳过，而不是当作算错：
    格式崩塌测的是「模型愿不愿意把整个状态重写一遍」，不是「它能不能维持状态」。
    两个口径都要报，差得远就说明该配置的结论被输出格式绑架了。
    """
    ok = run["step_ok"]
    if not format_aware:
        dev = run.get("first_dev")
        return (dev - 1) if dev is not None else len(ok)
    pf = set(run.get("parse_fail") or [])
    n = 0
    for i, good in enumerate(ok, start=1):
        if i in pf:
            continue
        if not good:
            break
        n += 1
    return n


def observed(run: dict, *, format_aware: bool) -> tuple[int, int, bool]:
    """(全对前缀, 实际观测到的步数, 是否真的断裂)。

    第三项是**右删失**标记。中途因基础设施失败（HTTP/timeout）死掉的 run，在它死之前
    没有断裂 —— 把它当作「没活到第 k 步」会系统性低估生存率。本轮 130 条里有 25 条如此，
    占 19%，不处理会把曲线整体压低。
    """
    ok = run["step_ok"]
    pre = prefix_of(run, format_aware=format_aware)
    broke = pre < len(ok)          # 在观测窗口内真的出现了错误
    return pre, len(ok), broke


# 「规格歧义」的检出阈值：首错落在第 1 步、且只错一个字段的 run 占比。
# 第 1 步还没有任何累积状态，所以那一步错**单个**字段，几乎只能是「模型猜不到我们的书写约定」，
# 不是执行能力不足。
SPEC_AMBIGUITY_LIMIT = 0.30


def spec_ambiguity(runs: list[dict]) -> tuple[float, dict[str, int]]:
    """`(首错在第1步且只错一个字段的比例, 那些字段的计数)`。

    ## 为什么需要这个检查

    闸门 i 验的是 `parse_state(render(s)) == gradable(s)` —— **我们自己**的渲染与解析自洽。
    它抓不到另一类缺陷：一个字段在我们代码里完美往返，但规则文本没把书写**约定**说清楚，
    模型猜不到，于是每条 run 都在第 1 步栽在那个字段上。

    实测（2026-08-05，`codetrace/w2b8s200+undo` 与 `+loop`）：gpt-5.5 在 27/27 与 15/15 条
    run 上第 1 步就错，格式失败率 **0%**，而 `step_diag` 显示每次都是
    `single_field` 且字段是 `log_sizes` / `recent_sizes` —— 变量值全对。
    根因是规则只说「列出变量在那次改动前的值」，没说是**只列被改动的**还是**全部列出**。
    那不是难度，是规格歧义；不改文本就等于在测「能不能猜中我们的约定」。

    修法是把约定写进规则文本，不是放宽判分——放宽会把该测的东西一起放掉。
    """
    if not runs:
        return 0.0, {}
    hits, fields = 0, defaultdict(int)
    for r in runs:
        if r.get("first_dev") != 1:
            continue
        for d in r.get("step_diag") or []:
            if d.get("t") != 1:
                continue
            diff = d.get("diff") or {}
            if diff.get("kind") == "single_field":
                hits += 1
                for name, _idx in diff.get("fields") or []:
                    fields[name] += 1
            break
    return hits / len(runs), dict(fields)


def censor_reason(run: dict) -> str:
    """`""` 没被截断 / `"safety"` 被提示词安全分类器打掉 / `"infra"` 其他基础设施失败。

    **为什么要单独报 safety**：这类删失只在历史长到一定程度后才发生（实测死亡深度中位
    76 步，范围 17–139），所以它**专门削薄曲线的深处**——正是形状信息所在的位置。它和
    模型能力无关，读者必须能看见它，否则会把「深处样本变少」误读成模型的性质。

    实测两种口径（2026-08-04，v5+v6 共 141 条 run 里 12 条、8.5%）：

    - `content_filter` + `jailbreak: detected`（Azure 内容管理）——集中在 `gpt-5.6-sol`
    - `invalid_prompt`「flagged as potentially violating our usage policy」——见于 `gpt-5.5`

    两者都是**提示词侧**分类器误伤长程执行的重复状态转储，不是模型拒答。12 条里有 4 条
    在被打掉时**仍然全对**，所以触发与「是否已经出错」无关。
    """
    err = str(run.get("error") or "")
    if not err:
        return ""
    if "content_filter" in err or "invalid_prompt" in err or "jailbreak" in err:
        return "safety"
    return "infra"


def survival(records: list[tuple[int, int, bool]], horizon: int) -> np.ndarray:
    """Kaplan-Meier 生存曲线，正确处理右删失。

    风险集 = 「在第 k 步之前既没断裂、也没被删失」的 run。删失的 run 只在它被观测到的
    范围内贡献分母，之后退出风险集，而不是被当成失败。
    """
    surv = np.ones(horizon)
    s = 1.0
    for i, k in enumerate(range(1, horizon + 1)):
        at_risk = sum(1 for pre, seen, _ in records if pre >= k - 1 and seen >= k)
        died = sum(1 for pre, seen, broke in records if broke and pre == k - 1 and seen >= k)
        if at_risk:
            s *= (1.0 - died / at_risk)
        surv[i] = s
    return surv


def breakpoint_at(curve: np.ndarray, level: float) -> float:
    """曲线跌破 level 的第一个 k；始终没跌破则返回 >horizon（用 len+0.5 标记）。"""
    below = np.nonzero(curve < level)[0]
    return float(below[0] + 1) if below.size else float(len(curve)) + 0.5


def cluster_bootstrap(
    by_instance: dict[str, list[int]], horizon: int, n: int = 2000, seed: int = 7
) -> tuple[np.ndarray, np.ndarray]:
    """按**实例**重采样的生存曲线 95% 区间。"""
    rng = np.random.default_rng(seed)
    keys = list(by_instance)
    if len(keys) < 2:
        flat = [p for v in by_instance.values() for p in v]
        c = survival(flat, horizon)
        return c, c
    draws = np.empty((n, horizon))
    for i in range(n):
        pick = [keys[j] for j in rng.integers(0, len(keys), len(keys))]
        flat = [p for k in pick for p in by_instance[k]]
        draws[i] = survival(flat, horizon)
    return np.percentile(draws, 2.5, axis=0), np.percentile(draws, 97.5, axis=0)


def b50_interval(
    by_instance: dict[str, list[tuple[int, int, bool]]], horizon: int,
    n: int = 2000, seed: int = 11
) -> tuple[float, float]:
    """B50 本身的 95% 区间，按**实例**重采样。

    比较两个模型「谁走得更远」必须用这个区间，而不是生存曲线在某一点的区间：
    B50 是曲线穿过 0.5 的**位置**，它的不确定性来自整条曲线的抖动。
    区间重叠就判不可分辨——这条规则在看数据之前写死（见 doc/step-scaling-draft-2026-08-03.md
    的预注册节），否则事后挑口径能挑出任何序。
    """
    rng = np.random.default_rng(seed)
    keys = list(by_instance)
    if len(keys) < 2:
        return (float("nan"), float("nan"))
    draws = np.empty(n)
    for i in range(n):
        pick = [keys[j] for j in rng.integers(0, len(keys), len(keys))]
        flat = [r for k in pick for r in by_instance[k]]
        draws[i] = breakpoint_at(survival(flat, horizon), 0.5)
    return (float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)))


# 比较模型用的固定步数。`B50` 是分位点，曲线在 0.5 附近一平，它的区间就炸开
# （实测 `life/w2s48` 上 5.5 是 30 [7,>48]、5.6 是 15 [7,37]，完全没有判别力）。
# 固定步数处的存活率 S(k) 是二项量，区间紧得多，同一批数据就能分出 5.4 落后于另两个。
# 所以：**比较用 S(k)，B50 只当头条摘要**。
COMPARE_AT = (5, 10, 20)


def compare_points(horizon: int, explicit: tuple[int, ...] | None = None) -> list[int]:
    """该行要报哪些 S(k)。

    固定的 (5,10,20) 是给 48 步窗口选的，搬到长窗口上就失效：`ledger/w3s150` 实测
    S(5)=S(10)=S(20)=1.00 三个模型全一样，而 S(150) 是 0.95 / 0.65 / 0.60——判别力
    全在窗口末端，固定列恰好在数据最好的格上什么都看不见。所以长窗口要按比例补点。

    补点规则刻意保守：先保留窗口内的固定点（已发表的数字要能对上），再补满窗一点；
    窗口长到固定点连一半都盖不住时（≥4×）才补中点。最多 5 列。
    """
    if explicit:
        return sorted({k for k in explicit if 1 <= k <= horizon})
    pts = {k for k in COMPARE_AT if k <= horizon}
    top = max(pts) if pts else 0
    if horizon > 2 * top:
        pts.add(horizon)
        if horizon >= 4 * top:
            pts.add(horizon // 2)
    return sorted(pts)


def sk_interval(
    by_instance: dict[str, list[tuple[int, int, bool]]], horizon: int, k: int,
    n: int = 2000, seed: int = 13
) -> tuple[float, float, float]:
    """(S(k), lo, hi)，按实例重采样。"""
    keys = list(by_instance)
    flat = [x for v in by_instance.values() for x in v]
    pt = float(survival(flat, horizon)[min(k, horizon) - 1])
    if len(keys) < 2:
        return pt, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = np.empty(n)
    for i in range(n):
        pick = [keys[j] for j in rng.integers(0, len(keys), len(keys))]
        draws[i] = survival([x for kk in pick for x in by_instance[kk]], horizon)[min(k, horizon) - 1]
    return pt, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def assert_format_aware_is_possible(rows: list[dict]) -> None:
    """`--format-aware` 与 `--stop-at-first-dev` 不兼容，必须报错而不是给个错数。

    format-aware 的算法是「把格式失败步当未评估、跳过继续数」，它需要**首偏之后的步**。
    而首偏即停的 run 里那些步根本没跑。若不拦住，这类 run 的 format-aware 前缀会恰好等于
    首偏前的长度，看起来完全正常——于是一个静默偏低的存活率就混进对照口径里，
    而两种口径的差值正是本仓用来判断「结论是否被输出格式绑架」的那个量。
    """
    bad = [r["instance_id"] for r in rows if r.get("stopped_at_first_dev")]
    if bad:
        raise SystemExit(
            f"--format-aware 不能用于 --stop-at-first-dev 的数据（{len(bad)} 条 run，"
            f"如 {bad[0]}）：首偏之后的步没有跑，无法跳过格式失败步继续数。\n"
            "要两种口径都报，就必须跑完整窗口。"
        )


def load(paths: list[str]) -> list[dict]:
    rows = []
    for pattern in paths:
        for path in sorted(glob.glob(pattern)) or [pattern]:
            for line in Path(path).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))
    return [r for r in rows if r.get("step_ok")]


def group(rows: list[dict]) -> dict[tuple[str, str, str], list[dict]]:
    """(model, 域/格, 臂) -> runs。格必须进键：同域不同格是不同任务。"""
    out: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for r in rows:
        cell = r.get("cell") or str(r["steps"])
        out[(r["model"], f"{r['domain']}/{cell}", r["arm"])].append(r)
    return out


def curves(rows: list[dict], *, format_aware: bool = False,
           compare_at: tuple[int, ...] | None = None) -> dict:
    """每组的生存曲线、断裂点与区间。"""
    out = {}
    for key, runs in group(rows).items():
        horizon = max(r["steps"] for r in runs)
        by_inst: dict[str, list[tuple[int, int, bool]]] = defaultdict(list)
        for r in runs:
            by_inst[r["instance_id"]].append(observed(r, format_aware=format_aware))
        flat = [p for v in by_inst.values() for p in v]
        curve = survival(flat, horizon)
        censored = sum(1 for _pre, _seen, broke in flat if not broke and _seen < horizon)
        safety = sum(1 for r in runs if censor_reason(r) == "safety")
        b50_ci = b50_interval(by_inst, horizon)
        lo, hi = cluster_bootstrap(by_inst, horizon)
        out[key] = {
            "horizon": horizon,
            "n_runs": len(runs),
            "n_instances": len(by_inst),
            "censored": censored,
            "safety_censored": safety,
            "survival": curve.tolist(),
            "ci_lo": lo.tolist(),
            "ci_hi": hi.tolist(),
            "B90": breakpoint_at(curve, 0.9),
            "B50": breakpoint_at(curve, 0.5),
            "B50_ci": b50_ci,
            "sk": {str(k): sk_interval(by_inst, horizon, k)
                   for k in compare_points(horizon, compare_at)},
            "B10": breakpoint_at(curve, 0.1),
            "complete": float(curve[-1]),
            "parse_fail_steps": float(np.mean([len(r.get("parse_fail") or []) for r in runs])),
        }
    return out


def split_cell(task: str) -> tuple[str, str]:
    """`ledger/w2s48+defer` -> (基线任务 `ledger/w2s48`, 设定 `defer`)。

    机制对比要把「同一批题的纯顺序版与加机制版」放进同一个面板，所以基线名去掉机制后缀，
    机制名单独拿出来当曲线标签。`@变体` 归到设定里（它也是同参数下的另一种排布）。
    """
    dom, _, cell = task.partition("/")
    base, plus, mech = cell.partition("+")
    variant = ""
    if "@" in base:
        base, _, variant = base.partition("@")
    if "@" in mech:
        mech, _, variant = mech.partition("@")
    setting = "+".join(x for x in (mech, variant) if x) or "none"
    return f"{dom}/{base}", setting


def _crossings(items: list[tuple[str, dict]]) -> list[int]:
    """面板里两条曲线互换上下位置的步；只保留**两端区间都分开**的那些。

    交叉是本仓最重要的读数之一（v7：`gpt-5.4` 在第 20 步领先、第 75 步落后，两端区间都不重叠），
    但曲线在中段互相缠绕时会产生一堆假交叉，所以要求交叉前后各存在一个「区间不重叠」的点，
    否则不画——图上一条竖线的说服力太强，不能拿噪声去换。
    """
    out = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i][1], items[j][1]
            n = min(a["horizon"], b["horizon"])
            sa, sb = np.array(a["survival"][:n]), np.array(b["survival"][:n])
            sep = (np.array(a["ci_lo"][:n]) > np.array(b["ci_hi"][:n])) |                   (np.array(b["ci_lo"][:n]) > np.array(a["ci_hi"][:n]))
            # 用「最近一个非零符号」而不是相邻比较：两条曲线在交叉点恰好相等时 sign=0，
            # 相邻比较会把这个交叉整个漏掉（构造数据里一碰就中）。
            sign = np.sign(sa - sb)
            last = 0.0
            for k in range(n):
                if sign[k] == 0:
                    continue
                if last and sign[k] != last:
                    # 交叉两侧都要有已判定的分离点
                    if sep[:k].any() and sep[k:].any():
                        out.append(k + 1)
                last = sign[k]
    return sorted(set(out))


def render(data: dict, out_path: Path, title: str, facet: str = "model") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # 图内全英文（与 make_figures.py 同一约定），因此不依赖 CJK 字体
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    # facet="model"     面板 = 任务，曲线 = 模型   —— 比模型能力
    # facet="mechanism"  面板 = 模型 × 域，曲线 = 机制设定 —— 比同一模型在不同设定下的断裂
    if facet == "mechanism":
        panels: dict[str, list] = {}
        for (model, task, arm), d in data.items():
            base, setting = split_cell(task)
            panels.setdefault(f"{model} · {base}", []).append((setting, d))
        # 只画真的有对照的面板：一个面板里至少两种设定，否则没有可比性
        panels = {k: v for k, v in panels.items() if len({s for s, _ in v}) >= 2}
        keys = sorted(panels)
        series = sorted({s for v in panels.values() for s, _ in v})
    else:
        keys = sorted({k[1] for k in data})
        series = sorted({k[0] for k in data})

    cols = min(3, max(1, len(keys)))
    rows_n = max(1, (len(keys) + cols - 1) // cols)
    fig, axes = plt.subplots(rows_n, cols, figsize=(4.2 * cols, 3.1 * rows_n), squeeze=False)
    palette = plt.get_cmap("tab10")
    color = {m: palette(i % 10) for i, m in enumerate(series)}

    for idx, key in enumerate(keys):
        ax = axes[idx // cols][idx % cols]
        if facet == "mechanism":
            items = [(s, d) for s, d in sorted(panels[key])]
        else:
            items = [(model, d) for (model, tk, arm), d in sorted(data.items()) if tk == key]
        for label, d in items:
            x = np.arange(1, d["horizon"] + 1)
            ax.plot(x, d["survival"], lw=1.7, color=color[label], label=label)
            ax.fill_between(x, d["ci_lo"], d["ci_hi"], color=color[label], alpha=0.13, lw=0)
            if d["B50"] <= d["horizon"]:
                ax.plot([d["B50"]], [0.5], "o", ms=4, color=color[label])
        # 曲线**交叉**处要标出来：那是「谁更强取决于地平线」的直接证据（v7 实测 gpt-5.4 与
        # gpt-5.5 在第 ~50 步互换位置）。只标区间也分开的交叉，避免把噪声画成结论。
        for cross in _crossings(items):
            ax.axvline(cross, color="0.35", lw=0.8, ls=":")
            ax.annotate(f"crossing\n@{cross}", xy=(cross, 0.62), fontsize=6.5,
                        ha="center", color="0.25")
        task = key
        ax.axhline(0.5, color="0.6", lw=0.8, ls="--")
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(task, fontsize=9)
        ax.set_xlabel("step", fontsize=8)
        ax.set_ylabel("P(first k steps all correct)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25, lw=0.5)
    for j in range(len(keys), rows_n * cols):
        axes[j // cols][j % cols].axis("off")

    # 图例必须覆盖**全部**曲线，不能只取第一个面板的：分面之后不同面板的曲线集合不同，
    # 取第一个面板会把只出现在别处的设定（例如 `event`）标成别的颜色的名字。
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=color[name], lw=1.7, label=name) for name in series]
    if handles:
        fig.legend(handles, series, loc="lower center", ncol=min(5, len(series)), fontsize=8,
                   frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    # `bbox_inches="tight"`：`suptitle` 比画布宽时会被两端截断（实测 v7 那张图的标题左右都缺字），
    # tight_layout 只管子图之间的间距，管不了超出画布的 suptitle 与图例。
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    print(f"-> {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--out", default="results/breakage.png")
    ap.add_argument("--json-out", default=None, help="同时把曲线与断裂点写成 json")
    ap.add_argument("--format-aware", action="store_true",
                    help="把格式失败步当未评估跳过，而不是当算错")
    ap.add_argument("--compare-at", default=None,
                    help="报哪些步的 S(k)，逗号分隔；默认短窗口用 5,10,20，长窗口再加 1/4、1/2、满窗")
    ap.add_argument("--facet", choices=("model", "mechanism"), default="model",
                    help="model=面板按任务、曲线按模型（比能力）；"
                         "mechanism=面板按模型×域、曲线按机制设定（比设定）")
    ap.add_argument("--title",
                    default="Long-horizon breakage: fraction of runs still exact after k steps")
    a = ap.parse_args()

    rows = load(a.results)
    if not rows:
        print("没有可用的 run")
        return 1
    if a.format_aware:
        assert_format_aware_is_possible(rows)
    compare_at = tuple(int(x) for x in a.compare_at.split(",") if x.strip()) if a.compare_at else None
    data = curves(rows, format_aware=a.format_aware, compare_at=compare_at)

    # `删失` 与 `格式` 必须逐行报：前者是基础设施失败（不算模型答错，但会削弱该行的功效），
    # 后者在本仓实测差两个数量级（gpt-4o 31% vs gpt-5.x 0%），不报就等于把它藏进分数里。
    # `安全` 是其中被提示词安全分类器打掉的条数（见 `censor_reason`）。它**不是 `删失` 的子集**：
    # 已经断裂之后才被打掉的 run 算「断裂」不算「删失」，但仍然计入 `安全`——那一列回答的是
    # 「这一行有多少条被基础设施以与能力无关的方式截短」，与 KM 的删失是两个问题。
    print(f"{'model':16s} {'域/格':26s} {'臂':22s} {'runs':>5s} {'inst':>5s} {'删失':>4s} "
          f"{'安全':>4s} {'格式%':>6s} {'B90':>6s} {'B50':>6s} {'B10':>6s} {'跑满':>6s}   B50 95%CI")
    for (model, task, arm), d in sorted(data.items()):
        def fmt(v):
            return f">{d['horizon']}" if v > d["horizon"] else f"{v:.0f}"
        pf_rate = d["parse_fail_steps"] / max(1, d["horizon"])
        print(f"{model:16s} {task:26s} {arm:22s} {d['n_runs']:5d} {d['n_instances']:5d} "
              f"{d['censored']:4d} {d['safety_censored']:4d} {pf_rate:6.1%} "
              f"{fmt(d['B90']):>6s} {fmt(d['B50']):>6s} {fmt(d['B10']):>6s} {d['complete']:6.2f}"
              f"   [{fmt(d['B50_ci'][0])}, {fmt(d['B50_ci'][1])}]")

    # 规格歧义警告：首错在第 1 步、且只错一个字段的比例过高时，测的是「猜不猜中书写约定」
    amb = []
    for (model, task, arm), runs in sorted(group(rows).items()):
        rate, fields = spec_ambiguity(runs)
        if rate >= SPEC_AMBIGUITY_LIMIT:
            amb.append((model, task, rate, fields))
    if amb:
        print("\n⚠️ === 疑似规格歧义（不是难度）===")
        print("  首错落在第 1 步、且只错单个字段——第 1 步没有累积状态，所以这几乎只能是"
              "\n  模型猜不到我们的书写约定。修规则文本，不要放宽判分。")
        for model, task, rate, fields in amb:
            print(f"  {model:14s}{task:24s} 占比 {rate:.0%}   字段 {fields}")

    ks = sorted({k for d in data.values() for k in d["sk"]}, key=int)
    if ks:
        print(f"\n=== 固定步数处的存活率 S(k)（比较模型用这个，不用 B50）===")
        print(f"{'model':16s} {'域/格':26s} " + "  ".join(f"{'S('+k+')':>20s}" for k in ks))
        for (model, task, _arm), d in sorted(data.items()):
            cells = []
            for k in ks:
                v = d["sk"].get(k)
                cells.append("—".rjust(20) if not v else
                             f"{v[0]:.2f} [{v[1]:.2f},{v[2]:.2f}]".rjust(20))
            print(f"{model:16s} {task:26s} " + "  ".join(cells))

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    render(data, out, a.title, facet=a.facet)
    if a.json_out:
        Path(a.json_out).write_text(
            json.dumps({"|".join(k): v for k, v in data.items()}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        print(f"-> {a.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
