"""用当前判分器重新评分已有轨迹，不改原始记录。

对 runs 目录下每条轨迹：按 (域, 档, 实例序号) 重建实例（校验 instance_id 与 trace_sha256），
读逐步记录里当时的模型回复，逐步用当前 grade_state 重判，写出重评分后的结果行。

- 原始结果行保持不变；重评分行写到 --out（目录结构与 runs 相同），并带上
  `grading_rules`、`parser_contract`（当前）、`first_dev_original`、`parser_contract_original`、
  `rescore_commit`（重评分时的代码版本）。
- 逐步记录按结果行的 batch_id 找：`<--transcripts-root>/<batch_id>/`。
- 续跑（--resumed）：如果 resumed 目录里有同名文件且已判分，就用续跑的结果行和它的逐步记录
  （其中前 N 步是重放的原回复）代替原轨迹；费用、调用次数、用时 = 原轨迹 + 续跑部分。
- 首错即停的轨迹：如果原来的首次失败步在新规则下判对，而记录里没有之后的步（也没有续跑），
  就记 `needs_continuation_from=<该步>`，`first_dev=None`，`model_status="untested_after"`。
  这些轨迹**不能**当作跑满，要从该步之后接着跑（scripts/run.py --resume-transcript）。
- 每条轨迹记一个 `failure_cause`（首次失败那一步）：
  refusal（content_filter）/ truncated（单次输出达到上限）/ format_final（格式重问后仍无法解析）/
  multi_state（多个 STATE 块，规则 g2）/ execution（解析成功但与参考不同）/
  context_limit（下一步的请求超出模型的上下文上限，没有回复；记为在那一步没有完成）/ none。
- 普通接口失败（断线、重试用尽）的结果行跳过（这些轨迹要重跑替换）；超出上下文上限的不跳过，
  因为重跑会在同一处再次失败。
  另记 `format_retry_recovered_steps`：首次失败之前、格式重问后成功的步。

用法：
  python3 scripts/rescore.py --runs results/main-2026-11-01/runs \
      --resumed results/main-2026-11-01/resumed-g2 \
      --transcripts-root results/transcripts --out results/main-2026-11-01/rescored-g2
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.grading.channels import GRADING_RULES, grade_state  # noqa: E402
from eval.runner.cases import cases_for_cell  # noqa: E402
from eval.runner.result_schema import parser_contract  # noqa: E402

SEED_START = 1000
REPO = Path(__file__).resolve().parents[1]


CONTEXT_LIMIT = re.compile(r"input token count exceeds the maximum|maximum context length|context[_ ]length[_ ]exceeded",
                           re.IGNORECASE)


def context_limited(row: dict) -> bool:
    """接口失败里的一种：请求的输入超出模型的上下文上限（全历史协议下历史越来越长）。
    它不是随机的断线，重跑会在同一处再次失败，所以不能像断线那样丢掉重跑。"""
    return row.get("model_status") == "not_scored" and bool(CONTEXT_LIMIT.search(row.get("error") or ""))


def scored_row(path: Path) -> dict | None:
    """最后一条判过分的结果行；超出上下文上限而停下的也算（按停下那一步记，见 rescore_file）。"""
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    scored = [r for r in rows if r.get("model_status") != "not_scored" or context_limited(r)]
    return scored[-1] if scored else None


def failure_cause(row: dict, step: dict, info: dict) -> str:
    stops = [u.get("stop") for u in (step.get("usage") or [])]
    refused = "content_filter" in stops or (
        not (step.get("reply") or "").strip()
        and any("content_filter" in w for w in (row.get("client_warnings") or []))
    )
    if refused:
        return "refusal"
    if "max_tokens" in stops:
        return "truncated"
    if info.get("multi_state"):
        return "multi_state"
    if info.get("parse_fail"):
        return "format_final"
    return "execution"


def _sum_usage(a: dict | None, b: dict | None) -> dict:
    a, b = a or {}, b or {}
    return {k: (a.get(k) or 0) + (b.get(k) or 0) for k in sorted(set(a) | set(b))}


def rescore_file(path: Path, tx_root: Path, resumed: Path | None = None) -> dict | None:
    row = scored_row(path)
    if row is None:
        return None
    rpath = resumed / path.parent.name / path.name if resumed else None
    rrow = scored_row(rpath) if rpath and rpath.exists() else None
    if rrow is not None:
        if (rrow["instance_id"], rrow["model"], rrow["arm"]) != (row["instance_id"], row["model"], row["arm"]):
            raise ValueError(f"{rpath}: 续跑记录与原轨迹不是同一条")
        row = rrow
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
    tx_path = tx_root / row["batch_id"] / (
        f"{dom}-{row['instance_id'].split('/')[-1]}-{row['model'].replace('/', '_')}"
        f"-{row['arm']}-rep{row.get('rep', 0)}.jsonl")
    steps = [json.loads(x) for x in tx_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if [s["t"] for s in steps] != list(range(1, len(steps) + 1)):
        raise ValueError(f"{tx_path}: 逐步记录的步号不连续")
    states = trace.states
    step_ok, diag, first, cause = [], [], None, "none"
    for s in steps:
        t = s["t"]
        ok, info = grade_state(s["reply"], system, states[t], states[t - 1])
        step_ok.append(ok)
        diag.append({"t": t, **info})
        if not ok and first is None:
            first, cause = t, failure_cause(row, s, info)
    hit_limit = context_limited(row)
    if hit_limit and first is None:
        # 下一步的请求超出上下文上限，没有得到回复：按「当前调用设置下在这一步没有完成」记
        first, cause = len(steps) + 1, "context_limit"
    if rrow is not None:
        old_first = (row.get("resume_source") or {}).get("first_dev")
        orig_contract = (row.get("resume_source") or {}).get("parser_contract")
        cost = dict(
            usage=_sum_usage(row.get("usage"), row.get("usage_replayed")),
            usd=(row.get("usd") or 0) + (row.get("usd_replayed") or 0),
            wall_s=(row.get("wall_s") or 0) + (row.get("wall_s_replayed") or 0),
            client_warnings=sorted(set(row.get("client_warnings") or []) | set(row.get("client_warnings_replayed") or [])),
            usd_resumed_part=row.get("usd"),
        )
    else:
        old_first = row.get("first_dev")
        orig_contract = row.get("parser_contract")
        cost = {}
        if hit_limit and not row.get("usd"):
            # 旧代码在接口失败时没把费用写进 usd（提交 6cd3c57 之后已修），从逐步记录补上
            cost = dict(usd=sum(u.get("usd") or 0 for s in steps for u in (s.get("usage") or [])))
    L = int(row.get("steps_requested") or row.get("cell_steps") or len(states) - 1)
    out = dict(row)
    out.update(cost)
    out.update(
        first_dev_original=old_first,
        parser_contract_original=orig_contract,
        parser_contract=parser_contract(system),
        grading_rules=GRADING_RULES,
        rescore_commit=_commit(),
        resumed_from=row.get("resumed_from"),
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
        out.update(model_status={"format_final": "unparseable", "context_limit": "context_limit"}.get(cause, "incorrect"))
    out["all_correct_prefix"] = (first - 1) if first is not None else len(steps)
    if first is None and len(steps) < L and out["model_status"] != "untested_after":
        raise ValueError(f"{path}: 没有失败却只有 {len(steps)}/{L} 步的逐步记录")
    return out


_COMMIT: str | None = None


def _commit() -> str:
    global _COMMIT
    if _COMMIT is None:
        _COMMIT = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
        if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "eval", "task_generator", "scripts/rescore.py"],
                          cwd=REPO).returncode:
            _COMMIT += "+dirty"
    return _COMMIT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--resumed", default=None, help="续跑结果目录（目录结构与 runs 相同）")
    ap.add_argument("--transcripts-root", required=True, help="逐步记录根目录；按结果行的 batch_id 找子目录")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs, tx, out = Path(a.runs), Path(a.transcripts_root), Path(a.out)
    resumed = Path(a.resumed) if a.resumed else None
    changed, pending, limited = [], [], []
    n = 0
    for path in sorted(runs.glob("*/*.jsonl")):
        r = rescore_file(path, tx, resumed)
        if r is None:
            pending.append(f"{path.parent.name}/{path.name}")
            continue
        n += 1
        dest = out / path.parent.name / path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(r, ensure_ascii=False) + "\n", encoding="utf-8")
        if r["failure_cause"] == "context_limit":
            limited.append(f"{path.parent.name}/{path.name}（前 {r['first_dev'] - 1} 步全对）")
        elif r["first_dev"] != r["first_dev_original"] or r["model_status"] == "untested_after":
            changed.append((path.parent.name, path.name, r["first_dev_original"], r["first_dev"],
                            r["model_status"], r["needs_continuation_from"],
                            f"续跑自第 {r['resumed_from']} 步" if r.get("resumed_from") else ""))
    print(f"重评分 {n} 条轨迹（规则 {GRADING_RULES}，代码 {_commit()}），结果写到 {out}")
    if pending:
        print(f"没有判过分的结果行（还在跑或接口失败未重跑）{len(pending)} 条：", *pending)
    if limited:
        print(f"超出上下文上限而停下的 {len(limited)} 条：", *limited)
    print(f"首次失败步有变化的 {len(changed)} 条：")
    for c in changed:
        print("  ", *c)


if __name__ == "__main__":
    main()
