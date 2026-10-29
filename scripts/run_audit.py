#!/usr/bin/env python3
"""跑「找出轨迹里第一个错步」这一形式（见 `eval/tasks/audit.py`）。

  python scripts/run_audit.py --domain ledger --cell w1s48 \\
      --model gpt-5.5 --provider azure56 --depths 4,12,24,40 --instances 6

## 输出

每个 (实例, 注入深度 t) 一个比特，外加**干净对照**（答案 `none`）。
汇总看两条轴：

- 按**注入深度 t**：深处的错误是不是更难发现（直接延伸 §XXV）；
- 按**轨迹长度 n**：换更长的格就是审计地平线。

⚠️ 干净对照不是可选项。没有它，一个「总是报个步号」的模型也能拿分，
而我们分不出「找到了」与「猜了一个位置」。默认每个实例配一条。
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
from eval.tasks.audit import build_transcript, grade, prompt  # noqa: E402
from scripts.run_reach import build_client  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--model", default="mock")
    ap.add_argument("--provider", default="glm")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--depths", default="4,12,24,40", help="注入深度 t（逗号分隔）")
    ap.add_argument("--clean-per-instance", type=int, default=1,
                    help="每个实例配几条干净对照（0 会让分数没有意义，见文件头）")
    ap.add_argument("--instances", type=int, default=6)
    ap.add_argument("--seed-start", type=int, default=1000)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--timeout", type=float, default=1200.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ts = [int(x) for x in a.depths.split(",") if x.strip()]
    cases = cases_for_cell(a.domain, a.cell, a.instances, a.seed_start)
    if not cases:
        raise SystemExit(f"{a.domain}/{a.cell} 没有实例")
    if a.clean_per_instance <= 0:
        print("⚠️ 没有干净对照：「总是报个步号」的模型也会拿分，分数不可读")

    client = build_client(a)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tally: dict[str, int] = {}
    with out.open("a") as fh:
        for d, system, tr in cases:
            n = len(tr.states) - 1
            jobs = [t for t in ts if 1 <= t <= n] + [None] * a.clean_per_instance
            for t in jobs:
                rng = random.Random(f"{d['instance_id']}|audit|{t}")
                states, at, fam = build_transcript(system, tr, t, rng)
                if t is not None and at is None:
                    # 注入没成功（渲染不可见 / 破坏不变量 / 重演失败）——记下来但不计分，
                    # 否则一道**无解**的题会被算成模型没找到。
                    print(f"  – {d['instance_id'].split('/')[-1]} t={t}：注入未成功，跳过")
                    continue
                t0 = time.monotonic()
                try:
                    rec = client.chat([{"role": "user", "content": prompt(system, tr, states)}],
                                      max_tokens=a.max_tokens)
                except Exception as exc:  # noqa: BLE001
                    # 一次瞬时失败不该报废整批。`scripts/run.py` 早就是这么做的
                    # （把超时记成 infra 错误再继续）；新 runner 漏了这层，
                    # 结果 2026-08-14 `gpt-5.5` 的 audit2 被一次 ReadTimeout 整条崩掉，
                    # 只留下 2 条 —— 而它看起来和「跑完了但样本小」一模一样。
                    print(f"  ! {d['instance_id'].split('/')[-1]} t={at}：{type(exc).__name__} —— 记为 infra 并继续",
                          flush=True)
                    fh.write(json.dumps({
                        "form": "audit", "domain": a.domain, "cell": a.cell, "model": a.model,
                        "instance_id": d["instance_id"], "n": n, "t": at, "family": fam,
                        "ok": False, "kind": "infra", "said": None,
                        "error": f"{type(exc).__name__}: {exc}"[:200],
                        "wall_s": round(time.monotonic() - t0, 1),
                        "run_key": f"audit|{a.model}|{d['instance_id']}|{at}",
                    }, ensure_ascii=False) + "\n")
                    fh.flush()
                    tally["infra"] = tally.get("infra", 0) + 1
                    continue
                res = grade(rec.text or "", at)
                # 判不出答案时**留证**：没有回复片段就分不出「模型跑题」与「回复为空」，
                # 而这两者一个是任务设计问题、一个是基础设施问题。
                snippet = None
                if res["kind"] in ("no_answer", "unparseable"):
                    txt = (rec.text or "").strip()
                    snippet = (txt[:150] + " … " + txt[-150:]) if len(txt) > 320 else txt
                tally[res["kind"]] = tally.get(res["kind"], 0) + 1
                fh.write(json.dumps({
                    "form": "audit", "domain": a.domain, "cell": a.cell, "model": a.model,
                    "instance_id": d["instance_id"], "n": n, "t": at, "family": fam,
                    "ok": res["ok"], "kind": res["kind"], "said": res["said"],
                    "reply_len": len(rec.text or ""), "snippet": snippet,
                    "wall_s": round(time.monotonic() - t0, 1),
                    "usage": {"prompt_tok": rec.usage.prompt_tok,
                              "completion_tok": rec.usage.completion_tok,
                              "reasoning_tok": rec.usage.reasoning_tok},
                    "run_key": f"audit|{a.model}|{d['instance_id']}|{at}",
                }, ensure_ascii=False) + "\n")
                fh.flush()
                print(f"  {'✓' if res['ok'] else '✗'} {d['instance_id'].split('/')[-1]} "
                      f"真值={at} 答={res['said']} ({res['kind']})", flush=True)
    print(f"\n-> {out}")
    for k in sorted(tally):
        print(f"  {k:16s}{tally[k]:4d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
