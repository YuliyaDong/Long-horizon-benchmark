#!/usr/bin/env python3
"""跑「给起点与终点，找计划」这一形式（见 `eval/tasks/reach.py`）。

  python scripts/run_reach.py --domain s5perm --cell w8s150@cascade \\
      --model gpt-5.5 --provider azure56 --distances 2,4,8,16 --instances 6

## 输出的是什么

每个 (实例, 目标距离 k) 一个比特：找没找到有效计划。汇总成 `S(k)` ——
**目标在 k 步之外时仍能解出的比例**。B50 = 一半实例还能解出的计划长度。

⚠️ 这个 `k` 与前向任务的 `k` **不是一回事**：前者是「目标有多远」，
后者是「走对了多少步」。同一个模型两个数不同是正常的，那正是加这个形式的理由。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.runner.cases import cases_for_cell  # noqa: E402
from eval.tasks.reach import (  # noqa: E402
    grade_plan, make_target, prompt, require_complete_affordances, target_spread)


def build_client(a):
    from eval.runner.client import AzureResponsesClient, GLMClient, LocalChatClient, OAIClient

    if a.provider == "azure56":
        return AzureResponsesClient(a.model, reasoning_effort=a.effort, timeout_s=a.timeout)
    if a.provider == "tuzi":
        return OAIClient(a.model, 3, 0.0, timeout_s=a.timeout)
    if a.provider == "local_chat":
        return LocalChatClient(a.model, 3, 0.0, timeout_s=a.timeout)
    return GLMClient(a.model, 3, 0.0, timeout_s=a.timeout)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--model", default="mock")
    ap.add_argument("--provider", default="glm")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--distances", default="2,4,8,16",
                    help="目标距离 k（逗号分隔）——这是难度轴")
    ap.add_argument("--instances", type=int, default=6)
    ap.add_argument("--seed-start", type=int, default=1000)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--timeout", type=float, default=1200.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    require_complete_affordances(a.domain)   # 先拒绝，别产出判分器造的结论
    ks = [int(x) for x in a.distances.split(",") if x.strip()]
    cases = cases_for_cell(a.domain, a.cell, a.instances, a.seed_start)
    if not cases:
        raise SystemExit(f"{a.domain}/{a.cell} 没有实例")

    # 预检：这些 k 真的把目标推远了吗？（§X 的「旋钮虚不虚」判据）
    spread = target_spread(cases[0][1], cases[0][2].states[0], ks, random.Random(0))
    print("目标与起点相差的可判分字段数（按 k）：",
          "  ".join(f"k={k}:{v:.1f}" for k, v in spread.items()))
    flat = [k for i, k in enumerate(ks[1:], 1)
            if spread[k] == spread[k] and spread[ks[i - 1]] == spread[ks[i - 1]]
            and spread[k] <= spread[ks[i - 1]] * 1.1]
    if flat:
        print(f"⚠️ k={flat} 相比前一档只把目标推远 <10% —— 这些档**很可能饱和**，"
              f"跑出来的差异读不出难度。s5perm 上 k>32 就是这样（距离上限 32）。")

    client = build_client(a)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_ok = 0
    with out.open("a") as fh:
        for d, system, tr in cases:
            for k in ks:
                # 目标由**实例 id + k** 决定的随机流生成 ⇒ 同一道题在任何机器上一样
                rng = random.Random(f"{d['instance_id']}|{k}")
                s0 = tr.states[0]
                tgt, path = make_target(system, s0, k, rng)
                if len(path) < k:
                    # 走不满 k 步（可选动作耗尽）——这道题的实际距离不是 k，跳过而不是硬记
                    print(f"  跳过 {d['instance_id'].split('/')[-1]} k={k}：只走出 {len(path)} 步")
                    continue
                t0 = time.monotonic()
                msgs = [{"role": "user", "content": prompt(system, s0, tgt, k)}]
                try:
                    rec = client.chat(msgs, max_tokens=a.max_tokens)
                except Exception as exc:  # noqa: BLE001
                    # 同 run_audit：一次瞬时失败只该丢一题，不该丢整批。
                    print(f"  ! {d['instance_id'].split('/')[-1]} k={k}："
                          f"{type(exc).__name__} —— 记为 infra 并继续", flush=True)
                    fh.write(json.dumps({
                        "form": "reach", "domain": a.domain, "cell": a.cell,
                        "model": a.model, "instance_id": d["instance_id"], "k": k,
                        "reached": False, "steps": 0, "kind": "infra",
                        "error": f"{type(exc).__name__}: {exc}"[:200],
                        "wall_s": round(time.monotonic() - t0, 1),
                        "run_key": f"reach|{a.model}|{d['instance_id']}|{k}",
                    }, ensure_ascii=False) + "\n")
                    fh.flush()
                    continue
                lines = (rec.text or "").strip().splitlines()
                res = grade_plan(system, s0, tgt, lines)
                n_ok += bool(res["reached"])
                row = {
                    "form": "reach", "domain": a.domain, "cell": a.cell,
                    "model": a.model, "instance_id": d["instance_id"],
                    "k": k, "reached": res["reached"], "steps": res["steps"],
                    "error": res["error"], "ref_len": len(path),
                    "wall_s": round(time.monotonic() - t0, 1),
                    "usage": {"prompt_tok": rec.usage.prompt_tok,
                              "completion_tok": rec.usage.completion_tok,
                              "reasoning_tok": rec.usage.reasoning_tok},
                    "run_key": f"reach|{a.model}|{d['instance_id']}|{k}",
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                mark = "✓" if res["reached"] else "✗"
                print(f"  {mark} {d['instance_id'].split('/')[-1]} k={k:3d} "
                      f"用了 {res['steps']} 步 {res['error'] or ''}"[:110], flush=True)
    print(f"\n-> {out}   解出 {n_ok}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
