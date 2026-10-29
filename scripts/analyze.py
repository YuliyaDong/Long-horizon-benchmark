#!/usr/bin/env python3
"""从 run 记录算指标并出报表。

  python scripts/analyze.py --runs results/runs-mock.jsonl --out results/report-mock.md
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eval.analysis.horizon import (
    bootstrap_ci,
    fit_slope,
    fit_horizon,
    fit_weibull,
    h_pred,
    hazard,
    horizon_nonparam,
    rho_vote,
)
from eval.analysis.compat import assert_compatible_groups


_CACHE: dict = {}


def is_incomplete(r: dict) -> bool:
    return len(r["step_ok"]) < r["steps"]


def adj_prefix(r: dict) -> int:
    """格式修正后的全对前缀：把格式失败步当"未评估"跳过，遇到真正的算错才停。"""
    pf = set(r.get("parse_fail") or [])
    n = 0
    for i, ok in enumerate(r["step_ok"], start=1):
        if i in pf:
            continue
        if not ok:
            break
        n += 1
    return n


def hfmt(h: float, steps: int) -> str:
    """H 超过轨迹长度即右删失——必须显示为 >N，不能印一个拟合上界当成测量值。"""
    if h != h:  # nan
        return "-"
    return f">{steps}" if h > steps else f"{h:.1f}"


def think_of(r: dict) -> int:
    """thinking 档位。老数据没有该字段时由 reasoning_tok 反推——两种模式绝不能合并统计。"""
    v = r.get("thinking")
    if v is not None:
        return int(v)
    return 1 if r["usage"].get("reasoning_tok", 0) > 0 else 0


def summarize(rows: list[dict], key: tuple | None = None) -> dict:
    # 缓存键必须是分组键。原先用 id(rows)：一旦某个列表被回收、地址被复用，
    # 就会返回另一组的汇总。这里所有列表恰好都被 groups 持有，所以没出事，但这
    # 是一个"靠运气"的缓存。
    ck = key
    if ck is not None and ck in _CACHE:
        return _CACHE[ck]
    steps = max(r["steps"] for r in rows)
    # 未跑完的 run 右删失到实测步数；不可当满分
    prefixes = [
        (r["first_dev"] - 1) if r["first_dev"] is not None else len(r["step_ok"]) for r in rows
    ]
    step_ok = [ok for r in rows for ok in r["step_ok"]]
    # 单步准确率必须用**未被自身错误污染**的步来估：第 1 步（无历史错误）。
    # 用全部步估会把 self-conditioning 混进 H_pred，而 H_pred 的定义前提正是误差独立。
    ok1 = [r["step_ok"][0] for r in rows if r["step_ok"]]
    p1 = float(np.mean(ok1)) if ok1 else float("nan")
    # 首步格式失败会把整条 run 的前缀打成 0——单独报，避免格式问题冒充执行失败
    pf = [len(r.get("parse_fail") or []) for r in rows]
    pf_first = sum(1 for r in rows if 1 in (r.get("parse_fail") or []))
    p_hat = float(np.mean(step_ok)) if step_ok else float("nan")
    prefixes_adj = [adj_prefix(r) for r in rows]
    beta = fit_slope(prefixes, steps)
    h50 = fit_horizon(prefixes, steps, 0.5, beta=beta)
    h90 = fit_horizon(prefixes, steps, 0.9, beta=beta)
    lo, hi = bootstrap_ci(prefixes, steps, 0.5, n=300, beta=beta)
    wb = fit_weibull(prefixes, steps)
    sam = [s for r in rows for s in r.get("sample_ok", [])]
    tokens = [
        (r["usage"].get("completion_tok", 0) + r["usage"].get("reasoning_tok", 0)) / max(1, r["steps"])
        for r in rows
    ]
    usd = [r.get("usd", 0.0) for r in rows]
    probes = [r["probe_ok"] for r in rows if r.get("probe_ok") is not None]
    # 静默失败率：偏离后仍继续作答（本协议下总是继续）⇒ 用"首偏后答对步数"衡量恢复
    recov = [r["recovered"] for r in rows if r["first_dev"] is not None]
    out = {
        "incomplete_runs": sum(1 for r in rows if is_incomplete(r)),
        "parse_fail_steps": float(np.mean(pf)) if pf else 0.0,
        "parse_fail_at_step1": pf_first,
        "budget_exhausted": sum(r.get("budget_exhausted", 0) for r in rows),
        "beta": beta,
        "n_runs": len(rows),
        "steps": steps,
        "p_hat": p_hat,
        "H50": h50,
        "H50_ci": (lo, hi),
        "H50_np": horizon_nonparam(prefixes, steps, 0.5),
        "H50_adj": fit_horizon(prefixes_adj, steps, 0.5, beta=beta),
        "H50_np_adj": horizon_nonparam(prefixes_adj, steps, 0.5),
        "H90": h90,
        "H90_np": horizon_nonparam(prefixes, steps, 0.9),
        "p_step1": p1,
        "H_pred50": h_pred(p1, 0.5),
        "coupling": (h50 / h_pred(p1, 0.5)) if 0 < p1 < 1 else float("nan"),
        "weibull_k": wb.k,
        "weibull_verdict": wb.verdict,
        "rho": rho_vote(sam) if sam else float("nan"),
        "tok_per_step": float(np.mean(tokens)) if tokens else 0.0,
        "usd_per_run": float(np.mean(usd)) if usd else 0.0,
        "probe_acc": float(np.mean(probes)) if probes else float("nan"),
        "mean_recovered": float(np.mean(recov)) if recov else 0.0,
        "hazard": hazard(prefixes, steps).tolist(),
        "prefixes": prefixes,
    }
    if ck is not None:
        _CACHE[ck] = out
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", "--runs", dest="results", nargs="+", required=True,
                    help="输入结果文件（可 glob）")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    rows = []
    for f in a.results:
        for line in Path(f).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    # 报错的 run **不整条丢弃**：它在 error 之前的步是真实观测，按观测步右删失即可。
    # 旧行为（丢弃）有两个后果：一条只在格式重问时打了个嗝的完整 run 被整条扔掉；
    # 中途死掉的 run 从不进入统计，于是 incomplete_runs 这一列永远是 0（形同虚设）。
    ok = [r for r in rows if r.get("step_ok")]
    assert_compatible_groups(ok)
    dropped = len(rows) - len(ok)
    errored = sum(1 for r in ok if r.get("error"))
    groups: dict[tuple, list[dict]] = defaultdict(list)
    # 分组键含配置指纹：跨配置（thinking / structured / 温度 / 记法 / 生成器版本）
    # 的行绝不合并——否则对比在统计层就已失效。
    for r in ok:
        cid = r.get("config_id") or f"legacy-think{think_of(r)}"
        # 分组键必须含**格**：同一域的 w1/w2/w3 每步工作量不同，合并后 p̂ 与 H
        # 都是跨难度的平均值，而 steps=max(...) 还会把不同轨迹长度混进同一条 H 拟合。
        cell = r.get("cell") or str(r["steps"])
        groups[(r["model"], f"think{think_of(r)}/{cid[:6]}", f"{r['category']}/{cell}", r["arm"])].append(r)

    lines = [
        "# LHEF 先导结果",
        "",
        f"共 {len(ok)} 条 run 进入统计（其中 {errored} 条中途报错、按观测步右删失；"
        f"{dropped} 条零观测步被丢弃）。",
        "",
        "| model | think | 域/格 | 臂 | runs | steps | p̂(全步) | p̂(第1步) | H@50 | 95%CI | H@50(非参) | H@90(非参) | β | H_pred@50 | 耦合度 | Weibull k | 判定 | ρ | tok/步 | probe | 首偏后恢复 | 格式失败步 | 预算耗尽步 | H@50(格式修正) |",
        "|" + "---|" * 24,
    ]
    dump = {}
    for key in sorted(groups):
        model, think, cat, arm = key
        s = summarize(groups[key], key)
        dump["|".join(key)] = s
        probe_txt = "-" if np.isnan(s["probe_acc"]) else f"{s['probe_acc']:.2f}"
        lines.append(
            f"| {model} | {think} | {cat} | {arm} | {s['n_runs']} | {s['steps']} | {s['p_hat']:.3f} | {s['p_step1']:.2f} | "
            f"{hfmt(s['H50'], s['steps'])} | [{hfmt(s['H50_ci'][0], s['steps'])},{hfmt(s['H50_ci'][1], s['steps'])}] | {s['H50_np']} | {s['H90_np']} | {s['beta']:.1f} | "
            f"{s['H_pred50']:.1f} | {s['coupling']:.2f} | {s['weibull_k']:.2f} | {s['weibull_verdict']} | "
            f"{s['rho']:.2f} | {s['tok_per_step']:.0f} | "
            f"{probe_txt} | {s['mean_recovered']:.1f} | {s['parse_fail_steps']:.1f}（首步 {s['parse_fail_at_step1']}） | {s['budget_exhausted']} | {hfmt(s['H50_adj'], s['steps'])}（非参 {s['H50_np_adj']}） |"
        )

    # p̂ 的正确来源：oracle 纠正臂（C）——它按构造从不条件在模型自身错误上。
    # 若无 C 臂，退化用第 1 步准确率；两者都不可用全部步（会把 self-conditioning 混进去）。
    lines += ["", "## 单步准确率来源", ""]
    for model, think in sorted({(k[0], k[1]) for k in groups}):
        for cat in sorted({k[2] for k in groups if k[0] == model and k[1] == think}):
            cs = [k for k in groups if k[:3] == (model, think, cat) and "oracle" in k[3]]
            if cs:
                sC = summarize(groups[cs[0]], cs[0])
                lines.append(
                    f"- **{model} / {think} / {cat}**：p̂(C 臂逐步) = {sC['p_hat']:.3f} "
                    f"⇒ H_pred@50 = {h_pred(sC['p_hat']):.1f}（优先用此值算耦合度）"
                )

    # A/B/C/D 派生量
    lines += ["", "## 协议格派生量", ""]
    for model, think in sorted({(k[0], k[1]) for k in groups}):
        for cat in sorted({k[2] for k in groups if k[0] == model and k[1] == think}):
            g = {
                k[3]: summarize(groups[k], k)
                for k in groups
                if k[0] == model and k[1] == think and k[2] == cat
            }
            A = g.get("minf-k1-rsnapshot")
            B = g.get("m1-k1-rsnapshot")
            C = g.get("m1-k1-rsnapshot-oracle")
            D = g.get("minf-k1-rsnapshot-oracle")
            if A and B:
                lines.append(
                    f"- **{model} / {think} / {cat}**：A/B = {A['H50']/max(B['H50'],1e-9):.2f}"
                    + (f"，A/D = {A['H50']/max(D['H50'],1e-9):.2f}" if D else "")
                    + (f"，C 的单步 p̂ = {C['p_hat']:.3f}（H_pred@50 = {h_pred(C['p_hat']):.1f}）" if C else "")
                )
    txt = "\n".join(lines) + "\n"
    print(txt)
    if a.out:
        Path(a.out).write_text(txt, encoding="utf-8")
        Path(a.out).with_suffix(".json").write_text(
            json.dumps(dump, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        print(f"-> {a.out}")


if __name__ == "__main__":
    main()
