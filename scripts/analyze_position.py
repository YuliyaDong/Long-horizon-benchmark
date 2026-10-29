#!/usr/bin/env python3
"""Test position-dependent one-step accuracy and the long-horizon drift gap.

The position file contains fresh-context interventions with oracle pre-states.
The trajectory file contains exact-snapshot full-history runs on the same
instances.  Two pre-registered questions are answered:

1. Does p_i decline with normalized trajectory position, after controlling for
   action type and instance?  We report a fixed-effect logistic slope and a
   conditional permutation p-value (alternative: negative slope).
2. Is observed N-step all-correct probability below the independent prediction
   product_i p_i?  Jeffreys posteriors for every p_i are propagated into the
   product; a posterior-predictive lower-tail p-value tests the observed count.

Infrastructure errors are excluded, never scored as model failures.  Parse
failures are model failures and remain in the denominator.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_rows(patterns: list[str]) -> list[dict]:
    rows = []
    for pattern in patterns:
        for filename in sorted(glob.glob(pattern)):
            for line in Path(filename).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def _design(rows: list[dict], adjusted: bool = False, positions=None):
    y = np.array([float(r["ok"]) for r in rows])
    pos = np.array(
        [float(r["position_frac"]) for r in rows] if positions is None else positions,
        dtype=float,
    )
    types = sorted({r["step_type"] for r in rows})
    instances = sorted({r["instance_id"] for r in rows})
    cols = [np.ones(len(rows)), pos]
    names = ["intercept", "position"]
    for level in types[1:]:
        cols.append(np.array([float(r["step_type"] == level) for r in rows]))
        names.append("type=" + level)
    for level in instances[1:]:
        cols.append(np.array([float(r["instance_id"] == level) for r in rows]))
        names.append("instance=" + level)
    if adjusted:
        for field in (
            "changed_fields",
            "pre_state_tokens",
            "truth_state_tokens",
            "action_tokens",
            "pre_pending",
            "pre_pending_legs",
        ):
            v = np.array([float(r.get(field, 0)) for r in rows])
            sd = float(v.std())
            if sd > 1e-9:
                cols.append((v - v.mean()) / sd)
                names.append(field)
    return np.column_stack(cols), y, names


def _fit_logit(X, y, ridge: float = 1e-6):
    beta = np.zeros(X.shape[1])
    penalty = np.eye(X.shape[1]) * ridge
    penalty[0, 0] = 0.0
    for _ in range(100):
        eta = np.clip(X @ beta, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        w = np.clip(p * (1 - p), 1e-7, None)
        h = X.T @ (w[:, None] * X) + penalty
        score = X.T @ (y - p) - penalty @ beta
        try:
            delta = np.linalg.solve(h, score)
        except np.linalg.LinAlgError:
            delta = np.linalg.pinv(h) @ score
        beta += delta
        if float(np.max(np.abs(delta))) < 1e-8:
            break
    return beta


def trend_test(rows: list[dict], permutations: int, seed: int, adjusted: bool = False) -> dict:
    if len(rows) < 4 or len({r["position"] for r in rows}) < 2 or len({r["ok"] for r in rows}) < 2:
        return {"beta": float("nan"), "odds_ratio": float("nan"), "p_perm": float("nan")}
    X, y, _ = _design(rows, adjusted=adjusted)
    beta = _fit_logit(X, y)[1]
    rng = np.random.default_rng(seed)
    # Under constant p_i, position labels are exchangeable within the same
    # instance and action type.  This preserves both task and type difficulty.
    strata: dict[tuple, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        strata[(row["instance_id"], row["step_type"])].append(i)
    base_pos = np.array([r["position_frac"] for r in rows], dtype=float)
    more_negative = 0
    effective = 0
    for _ in range(permutations):
        perm = base_pos.copy()
        changed = False
        for idx in strata.values():
            old = perm[idx].copy()
            shuffled = old.copy()
            rng.shuffle(shuffled)
            perm[idx] = shuffled
            changed = changed or not np.array_equal(old, shuffled)
        if not changed:
            continue
        Xp, _, _ = _design(rows, adjusted=adjusted, positions=perm)
        bp = _fit_logit(Xp, y)[1]
        more_negative += int(bp <= beta + 1e-12)
        effective += 1
    return {
        "beta": float(beta),
        "odds_ratio": float(math.exp(max(-50, min(50, beta)))),
        "p_perm": (1 + more_negative) / (1 + effective) if effective else float("nan"),
        "permutations": effective,
    }


def position_bins(rows: list[dict]) -> list[dict]:
    out = []
    for lo, hi in ((0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.000001)):
        part = [r for r in rows if lo <= r["position_frac"] < hi]
        k, n = sum(r["ok"] for r in part), len(part)
        if n:
            a, b = wilson(k, n)
            out.append({"range": f"{lo:.2f}-{min(hi,1):.2f}", "k": k, "n": n, "p": k / n, "ci": [a, b]})
    return out


def position_stats(rows: list[dict]) -> list[dict]:
    out = []
    for position in sorted({int(r["position"]) for r in rows}):
        part = [r for r in rows if int(r["position"]) == position]
        k, n = sum(r["ok"] for r in part), len(part)
        lo, hi = wilson(k, n)
        out.append(
            {
                "position": position,
                "position_frac": float(np.mean([r["position_frac"] for r in part])),
                "k": k,
                "n": n,
                "p": k / n,
                "ci": [lo, hi],
                "step_types": sorted({r["step_type"] for r in part}),
                "mean_changed_fields": float(np.mean([r.get("changed_fields", 0) for r in part])),
            }
        )
    return out


def type_stats(rows: list[dict]) -> list[dict]:
    out = []
    for kind in sorted({r["step_type"] for r in rows}):
        part = [r for r in rows if r["step_type"] == kind]
        k, n = sum(r["ok"] for r in part), len(part)
        lo, hi = wilson(k, n)
        out.append(
            {
                "step_type": kind,
                "k": k,
                "n": n,
                "p": k / n,
                "ci": [lo, hi],
                "mean_position": float(np.mean([r["position_frac"] for r in part])),
            }
        )
    return out


def gap_test(position_rows: list[dict], run_rows: list[dict], n_step: int, draws: int, seed: int) -> dict:
    cells: dict[tuple[str, int], list[bool]] = defaultdict(list)
    for row in position_rows:
        if row["position"] <= n_step:
            cells[(row["instance_id"], int(row["position"]))].append(bool(row["ok"]))

    runs_by_instance: dict[str, list[dict]] = defaultdict(list)
    for row in run_rows:
        if row.get("error") or len(row.get("step_ok") or []) < n_step:
            continue
        runs_by_instance[row["instance_id"]].append(row)

    usable = []
    for inst, runs in sorted(runs_by_instance.items()):
        if all((inst, i) in cells for i in range(1, n_step + 1)):
            usable.append((inst, runs))
    if not usable:
        return {"n_step": n_step, "error": "no instance has complete position coverage and trajectory runs"}

    rng = np.random.default_rng(seed)
    q_draws = []
    observed = total_runs = 0
    per_instance = []
    for inst, runs in usable:
        q = np.ones(draws)
        raw_product = 1.0
        for i in range(1, n_step + 1):
            obs = cells[(inst, i)]
            k, n = sum(obs), len(obs)
            # Jeffreys posterior prevents a handful of all-correct probes from
            # asserting p_i=1 with zero uncertainty.
            q *= rng.beta(k + 0.5, n - k + 0.5, size=draws)
            raw_product *= k / n
        success = sum(all(bool(x) for x in r["step_ok"][:n_step]) for r in runs)
        observed += success
        total_runs += len(runs)
        q_draws.append((q, len(runs)))
        per_instance.append(
            {
                "instance_id": inst,
                "position_repeats_min": min(len(cells[(inst, i)]) for i in range(1, n_step + 1)),
                "raw_product": raw_product,
                "posterior_product_mean": float(q.mean()),
                "trajectory_success": success,
                "trajectory_runs": len(runs),
            }
        )

    weighted_q = sum(q * nr for q, nr in q_draws) / total_runs
    simulated = np.zeros(draws, dtype=int)
    for q, nr in q_draws:
        simulated += rng.binomial(nr, q)
    predicted = float(weighted_q.mean())
    actual = observed / total_runs
    return {
        "n_step": n_step,
        "instances": len(usable),
        "trajectory_success": observed,
        "trajectory_runs": total_runs,
        "observed_success_rate": actual,
        "independent_prediction": predicted,
        "independent_prediction_ci": [float(np.quantile(weighted_q, 0.025)), float(np.quantile(weighted_q, 0.975))],
        "drift_gap_abs": predicted - actual,
        "observed_over_predicted": actual / predicted if predicted > 0 else float("nan"),
        "posterior_predictive_p_lower": float((1 + np.sum(simulated <= observed)) / (draws + 1)),
        "per_instance": per_instance,
    }


def matches_run(pos_cfg: dict, row: dict) -> bool:
    cfg = row.get("config") or {}
    return (
        row.get("model") == pos_cfg.get("model")
        and row.get("category") == pos_cfg.get("category")
        and row.get("cell") == pos_cfg.get("cell")
        and row.get("arm") == "minf-k1-rsnapshot"
        and cfg.get("provider") == pos_cfg.get("provider")
        and cfg.get("reasoning_effort") == pos_cfg.get("reasoning_effort")
        and cfg.get("thinking") == pos_cfg.get("thinking")
        and cfg.get("temperature") == pos_cfg.get("temperature")
        and cfg.get("max_tokens") == pos_cfg.get("max_tokens")
        and bool(cfg.get("structured")) == bool(pos_cfg.get("structured"))
        and bool(cfg.get("derive")) == bool(pos_cfg.get("derive"))
        and cfg.get("probe", True) is False
        and int(cfg.get("format_retries", 0)) == 0
        and cfg.get("mock_p") == pos_cfg.get("mock_p")
        and cfg.get("parser_contract") == pos_cfg.get("parser_contract")
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", nargs="+", required=True)
    ap.add_argument("--results", "--runs", dest="results", nargs="*", default=[],
                    help="轨迹侧输入结果文件")
    ap.add_argument("--target-n", default="auto", help="auto or comma-separated checkpoints")
    ap.add_argument("--permutations", type=int, default=2000)
    ap.add_argument("--draws", type=int, default=20000)
    ap.add_argument("--perm-seed", "--seed", dest="perm_seed", type=int, default=0,
                    help="置换检验的 RNG seed（与生成用 --seed-start 无关）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    raw_pos = [r for r in read_rows(args.positions) if r.get("record_kind") == "position_step"]
    raw_runs = read_rows(args.results)
    groups: dict[str, list[dict]] = defaultdict(list)
    configs = {}
    infra_errors = defaultdict(int)
    for row in raw_pos:
        cid = row["config_id"]
        configs[cid] = row["config"]
        if row.get("error"):
            infra_errors[cid] += 1
        else:
            groups[cid].append(row)

    reports = {}
    md = ["# Position-specific transition accuracy and drift gap", ""]
    for gi, cid in enumerate(sorted(groups)):
        rows = groups[cid]
        cfg = configs[cid]
        runs = [r for r in raw_runs if matches_run(cfg, r)]
        raw_trend = trend_test(rows, args.permutations, args.perm_seed + gi, adjusted=False)
        adj_trend = trend_test(rows, args.permutations, args.perm_seed + 1000 + gi, adjusted=True)
        bins = position_bins(rows)
        positions = position_stats(rows)
        types = type_stats(rows)
        max_n = min(r["steps"] for r in rows)
        if args.target_n == "auto":
            targets = sorted({max(1, max_n // 2), max_n})
        else:
            targets = [int(x) for x in args.target_n.split(",")]
        gaps = [gap_test(rows, runs, n, args.draws, args.perm_seed + n + gi * 100) for n in targets]
        report = {
            "config": cfg,
            "config_id": cid,
            "n_position_calls": len(rows),
            "infra_errors_excluded": infra_errors[cid],
            "instances": len({r["instance_id"] for r in rows}),
            "parse_failures": sum(r.get("parse_fail", False) for r in rows),
            "trend_type_instance_adjusted": raw_trend,
            "trend_plus_mechanical_covariates": adj_trend,
            "position_bins": bins,
            "positions": positions,
            "step_types": types,
            "gaps": gaps,
        }
        reports[cid] = report

        md += [
            f"## {cfg['model']} · {cfg['category']}/{cfg['cell']} · {cfg['reasoning_effort']}",
            "",
            f"Position calls: {len(rows)} valid, {infra_errors[cid]} infrastructure errors excluded; "
            f"instances={report['instances']}, parse failures={report['parse_failures']}.",
            "",
            f"Position slope β={raw_trend['beta']:.3f} (odds ratio end/start={raw_trend['odds_ratio']:.3f}, "
            f"one-sided conditional permutation p={raw_trend['p_perm']:.4f}).",
            "",
            "| position fraction | correct / n | p_i | 95% CI |",
            "|---|---:|---:|---:|",
        ]
        for b in bins:
            md.append(f"| {b['range']} | {b['k']} / {b['n']} | {b['p']:.3f} | [{b['ci'][0]:.3f}, {b['ci'][1]:.3f}] |")
        md += ["", "| exact position | type | correct / n | p_i | 95% CI | changed fields |", "|---:|---|---:|---:|---:|---:|"]
        for p in positions:
            md.append(
                f"| {p['position']} | {','.join(p['step_types'])} | {p['k']} / {p['n']} | "
                f"{p['p']:.3f} | [{p['ci'][0]:.3f}, {p['ci'][1]:.3f}] | "
                f"{p['mean_changed_fields']:.1f} |"
            )
        md += ["", "| step type | correct / n | p | mean position |", "|---|---:|---:|---:|"]
        for t in types:
            md.append(f"| {t['step_type']} | {t['k']} / {t['n']} | {t['p']:.3f} | {t['mean_position']:.2f} |")
        md += ["", "| N | observed | independent product | drift gap | obs/pred | lower-tail p |", "|---:|---:|---:|---:|---:|---:|"]
        for gap in gaps:
            if gap.get("error"):
                md.append(f"| {gap['n_step']} | - | - | - | - | {gap['error']} |")
            else:
                md.append(
                    f"| {gap['n_step']} | {gap['observed_success_rate']:.3f} "
                    f"({gap['trajectory_success']}/{gap['trajectory_runs']}) | "
                    f"{gap['independent_prediction']:.3f} | {gap['drift_gap_abs']:.3f} | "
                    f"{gap['observed_over_predicted']:.3f} | {gap['posterior_predictive_p_lower']:.4f} |"
                )
        md.append("")

    text = "\n".join(md) + "\n"
    print(text)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        path.with_suffix(".json").write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
