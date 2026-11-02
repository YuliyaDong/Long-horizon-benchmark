"""用当前判分器重新评分已有轨迹，不改原始记录。

对 runs 目录下每条轨迹：按 (域, 档, 实例序号) 重建实例（校验 instance_id 与 trace_sha256），
读逐步记录里当时的模型回复，逐步用当前 grade_state 重判，写出重评分后的结果行。

- 原始结果行保持不变；重评分行写到 --out（目录结构与 runs 相同），并带上
  `grading_rules`、`parser_contract`（当前）、`first_dev_original`、`parser_contract_original`。
- 首错即停的轨迹：如果原来的首次失败步在新规则下判对，而记录里没有之后的步，
  就记 `needs_continuation_from=<该步>`，`first_dev=None`，`model_status="untested_after"`。
  这些轨迹**不能**当作跑满，要从该步之后接着跑（scripts/run.py --resume-transcript）。
- 每条轨迹记一个 `failure_cause`（首次失败那一步）：
  refusal（content_filter，空回复）/ format_final（格式重问后仍无法解析）/
  multi_state（多个 STATE 块，规则 g2）/ execution（解析成功但与参考不同）/ none。
  另记 `format_retry_recovered_steps`：首次失败之前、格式重问后成功的步。

用法：
  python3 scripts/rescore.py --runs results/main-2026-11-01/runs \
      --transcripts results/transcripts/main-2026-11-01 --batch-id main-2026-11-01 \
      --out results/main-2026-11-01/rescored-g2
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.grading.channels import GRADING_RULES, grade_state  # noqa: E402
from eval.runner.cases import cases_for_cell  # noqa: E402
from eval.runner.result_schema import parser_contract  # noqa: E402

SEED_START = 1000


def scored_row(path: Path) -> dict | None:
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    scored = [r for r in rows if r.get("model_status") != "not_scored"]
    return scored[-1] if scored else None


def failure_cause(row: dict, step: dict, info: dict) -> str:
    stops = [u.get("stop") for u in (step.get("usage") or [])]
    refused = "content_filter" in stops or (
        not (step.get("reply") or "").strip()
        and any("content_filter" in w for w in (row.get("client_warnings") or []))
    )
    if refused:
        return "refusal"
    if info.get("multi_state"):
        return "multi_state"
    if info.get("parse_fail"):
        return "format_final"
    return "execution"


def rescore_file(path: Path, tx_dir: Path) -> dict | None:
    row = scored_row(path)
    if row is None:
        return None
    m = re.search(r"-i(\d+)\.jsonl$", path.name)
    if m is None:
        raise ValueError(f"{path}: 文件名里没有实例序号 -i<k>")
    k = int(m.group(1))
    dom, cell = row["category"], row["cell"]
    _, system, trace = cases_for_cell(dom, cell, 1, SEED_START, offset=k)[0]
    if trace.instance_id != row["instance_id"]:
        raise ValueError(f"{path}: instance mismatch {trace.instance_id} != {row['instance_id']}")
    if row.get("trace_sha256") and trace.digest() != row["trace_sha256"]:
        raise ValueError(f"{path}: trace_sha256 mismatch")
    tx_path = tx_dir / (f"{dom}-{row['instance_id'].split('/')[-1]}-{row['model'].replace('/', '_')}"
                        f"-{row['arm']}-rep{row.get('rep', 0)}.jsonl")
    steps = [json.loads(x) for x in tx_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    states = trace.states
    step_ok, diag, first, cause = [], [], None, "none"
    for s in steps:
        t = s["t"]
        ok, info = grade_state(s["reply"], system, states[t], states[t - 1])
        step_ok.append(ok)
        diag.append({"t": t, **info})
        if not ok and first is None:
            first, cause = t, failure_cause(row, s, info)
    old_first = row.get("first_dev")
    L = int(row.get("steps_requested") or row.get("cell_steps") or len(states) - 1)
    out = dict(row)
    out.update(
        first_dev_original=old_first,
        parser_contract_original=row.get("parser_contract"),
        parser_contract=parser_contract(system),
        grading_rules=GRADING_RULES,
        rescored_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        step_ok=step_ok,
        step_diag=diag,
        first_dev=first,
        failure_cause=cause,
        format_retry_recovered_steps=[t for t in (row.get("parse_fail") or []) if first is None or t < first],
        needs_continuation_from=None,
    )
    if first is None and old_first is not None and len(steps) < L:
        # 原来的首次失败在新规则下判对，但之后的步没测过：不能当作跑满
        out.update(model_status="untested_after", needs_continuation_from=len(steps))
    elif first is None:
        out.update(model_status="correct")
    else:
        out.update(model_status={"format_final": "unparseable"}.get(cause, "incorrect"))
    out["all_correct_prefix"] = (first - 1) if first is not None else len(steps)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--transcripts", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs, tx, out = Path(a.runs), Path(a.transcripts), Path(a.out)
    changed = []
    n = 0
    for path in sorted(runs.glob("*/*.jsonl")):
        r = rescore_file(path, tx)
        if r is None:
            continue
        n += 1
        dest = out / path.parent.name / path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(r, ensure_ascii=False) + "\n", encoding="utf-8")
        if r["first_dev"] != r["first_dev_original"] or r["model_status"] == "untested_after":
            changed.append((path.parent.name, path.name, r["first_dev_original"], r["first_dev"],
                            r["model_status"], r["needs_continuation_from"]))
    print(f"重评分 {n} 条轨迹（规则 {GRADING_RULES}），结果写到 {out}")
    print(f"首次失败步有变化的 {len(changed)} 条：")
    for c in changed:
        print("  ", *c)


if __name__ == "__main__":
    main()
