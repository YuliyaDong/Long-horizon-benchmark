#!/usr/bin/env python3
"""在指定臂上跑模型，逐步程序判分，落 run 记录。

  # 用合成模型端到端验证流水线（不花钱）
  python scripts/run.py --all --model mock --p 0.93 --limit 2

  # 真实模型
  ZHIPU_API_KEY=... python scripts/run.py --all --model glm-5.2 --limit 2 --arms A
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.runner.cases import cases_for_cell
from eval.runner.client import (
    AzureResponsesClient,
    DeepSeekClient,
    GLMClient,
    LiteLLMClient,
    LocalChatClient,
    MockClient,
    OAIClient,
    ZhipuClient,
)
from eval.runner.protocol import Arm, run_instance
from eval.runner.store import RunStore, make_run_key
from eval.runner.result_schema import parser_contract
from eval.grading.channels import GRADING_RULES
from task_generator.core import registry
from task_generator.core.difficulty import case_metadata
from task_generator.core.driver import REPO
from task_generator.core.util import canon, sha256

ARMS = {
    # 规范 id 由格点 (m,k,r) 决定；别名说明语义。旧别名保留，见 doc/naming-plan.md。
    "hist": Arm(m="inf", k=1, r="snapshot"),            # 全历史 + 自带状态 = 真实地平线
    "hist.sig": Arm(m="inf", k=1, r="signature"),       # 廉价筛查通道，不作头条结论
    "relay": Arm(m="1", k=1, r="snapshot"),             # 失忆中继：只有状态误差传播
    "oneshot": Arm(m="1", k=1, r="snapshot", oracle_correct=True),   # 全新上下文 + oracle 真前态 = 纯单步 p
    "hist.oracle": Arm(m="inf", k=1, r="snapshot", oracle_correct=True),  # 只有历史污染
    "relay.vote3": Arm(m="1", k=3, r="snapshot"),       # MAKER 构型（估 rho）
    "win8": Arm(m="w8", k=1, r="snapshot"),             # 滑窗 8
    # 长度效应的干净对照（2026-08-05）：`hist.oracle` 证明「误差不传播时衰减仍在」，但它的
    # 上下文里同时堆积着每步的订正消息，所以「长度」与「订正累积」还没分开。
    # `win8.oracle` 把上下文钉在 8 步、订正照旧 —— 若它平，驱动量就是长度。
    "win8.oracle": Arm(m="w8", k=1, r="snapshot", oracle_correct=True),
    "hist.delta": Arm(m="inf", k=1, r="delta"),
    "win8.delta": Arm(m="w8", k=1, r="delta"),
    "oneshot.delta": Arm(m="1", k=1, r="delta"),
    "oneshot.delta.k3": Arm(m="1", k=3, r="delta"),
    "reset8": Arm(m="r8", k=1, r="snapshot"),
    "reset8.delta": Arm(m="r8", k=1, r="delta"),
}
# 旧臂名 -> 新臂名
ARM_ALIASES = {
    "A": "hist", "A_snap": "hist", "A_sig": "hist.sig", "B": "relay",
    "C": "oneshot", "D": "hist.oracle", "B_k3": "relay.vote3", "A_w8": "win8",
}


def parse_cells(category: str, spec: str | None) -> list[str | None]:
    """Parse ``--cells`` without splitting commas inside a cell name.

    Mechanism-composition cells use names such as
    ``w4s24+defer,undo,loop``.  Prefer that complete, registered name; only
    fall back to the legacy comma-separated list syntax when the complete
    value is not a cell in this domain.
    """
    if not spec or not spec.strip():
        return [None]
    spec = spec.strip()
    try:
        registry.resolve_cell(category, spec)
    except KeyError:
        return [cell.strip() for cell in spec.split(",") if cell.strip()]
    return [spec]


def transcript_dir(batch_id: str | None) -> Path:
    """Return a batch-scoped, repository-local transcript directory."""
    root = REPO / "results" / "transcripts"
    if not batch_id:
        return root
    out = (root / batch_id).resolve()
    try:
        out.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError("batch_id must keep transcripts inside results/transcripts") from exc
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", "--category", dest="domain")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--arms", default="hist", help="逗号分隔臂名，见 eval/README.md（旧名 A/B/C/D 仍可用）")
    ap.add_argument("--model", default="mock")
    # 表面外衣：s5perm 的核心设计是三件外衣包同一个 NC¹-complete 内核（S₅ word problem），
    # 用来查「测到的是执行能力还是表面形式」。此前没有这个旗标，那个设计从 runner 到不了。
    ap.add_argument("--variant", default="default",
                    help="规则变体（表面外衣）；s5perm: s5_pieces/s5_code/s5_boxes/z5_pieces。"
                         "⚠️ 非 default 时不走题库重放——库里存的是 default 外衣的实例")
    ap.add_argument(
        "--provider", default="glm", choices=["glm", "tuzi", "azure56", "local_chat", "litellm", "zhipu", "deepseek"]
    )
    ap.add_argument("--mock-p", "--p", dest="mock_p", type=float, default=0.93,
                    help="mock 的单步准确率")
    ap.add_argument("--instances", "--limit", dest="instances", type=int, default=2,
                    help="每格用几个实例")
    ap.add_argument("--cells", "--cell", dest="cells", default=None,
                    help="要跑的格，逗号分隔（接受旧格名）")
    ap.add_argument("--instance-start", dest="instance_start", type=int, default=0,
                    help="跳过入库格的前 N 个实例（分片并行用：同格拆多进程各跑一段）")
    ap.add_argument("--seed-start", "--seed0", dest="seed_start", type=int, default=1000,
                    help="未入库实验格的确定性起始 seed")
    ap.add_argument(
        "--strict-seeds",
        action="store_true",
        help="逐个使用 seed-start..seed-start+instances-1；任一生成闸门失败即终止",
    )
    ap.add_argument("--reps", "--runs", dest="reps", type=int, default=1,
                    help="每实例重复次数（pass^m 用）。注意：分析脚本的 --results 才是输入文件")
    ap.add_argument("--rep-start", type=int, default=0,
                    help="重复编号起点；并行分片时保证 (instance, rep) 唯一")
    ap.add_argument("--effort", "--thinking", "--reasoning-effort", dest="effort", default=None,
                    help="推理预算档位：minimal/low/medium/high/max，或整数 0..4；`none` = 该部署不支持推理参数，请求里省掉")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--api-max-tokens", type=int, default=None,
                    help="单次调用的输出上限（传给 API 的 max_tokens）。不给则等于 --max-tokens。"
                         "--max-tokens 同时用作格声明的 output_budget 门槛，而那是按整条轨迹的"
                         "快照总量算的（闸门 d）；逐步协议每次调用只输出一步，各家 API 的单次"
                         "上限又不同，所以两者要能分开设。写进 config，不在客户端里悄悄截断。")
    ap.add_argument("--timeout", type=float, default=1200.0, help="单次调用超时秒数")
    ap.add_argument("--format-retries", type=int, default=1, help="格式不合规时带提醒重问几次")
    ap.add_argument("--structured", action="store_true", help="强制 tool_use 结构化输出（消除解析失败）")
    ap.add_argument("--derive", action="store_true", help="要求先写出推导再给结果（把串行预算搬到可见通道）")
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-transcript", action="store_true", help="逐步留痕到 results/transcripts/")
    ap.add_argument("--no-probe", action="store_true", help="禁用随机附加 probe（漂移 gap 实验必须开）")
    ap.add_argument("--heartbeat", type=int, default=25,
                    help="每这么多步打印一行进度（0=关）。没有它就分不出「慢」和「卡死」。")
    ap.add_argument("--probe-at", default=None,
                    help="把 probe 打在指定深度（逗号分隔，如 10,40,80,120）而不是随机一步。"
                         "做「同一上下文深度上读得出来 vs 算得对」的对照用。")
    ap.add_argument("--stop-at-first-dev", action="store_true",
                    help="首偏即停：只做生存分析时省掉首错之后的步（200 步的 run 约省 2/3 "
                         "调用）。代价是放弃恢复率与吸收态例外分析，故默认关闭；"
                         "该开关会写进结果行 stopped_at_first_dev。")
    ap.add_argument("--batch-id", default=None, help="实验批次标签，写入每条原始记录")
    ap.add_argument("--resume-transcript", default=None,
                    help="续跑：原轨迹的逐步记录（transcript jsonl）。记录里的步不调用模型，回复原样"
                         "放回历史并用当前判分器重判，之后的步正常调用。用于判分规则修正后，从原来"
                         "首错即停的位置接着跑。须与 --resume-row 同用，且 --batch-id 与原批次不同"
                         "（否则新的逐步记录会覆盖原记录）。")
    ap.add_argument("--resume-row", default=None,
                    help="续跑：原轨迹的结果文件（取其中最后一条判过分的结果行），用于核对实例、"
                         "沿用重放步的格式重问记录和费用。")
    a = ap.parse_args()
    resume = None
    if a.resume_transcript or a.resume_row:
        if not (a.resume_transcript and a.resume_row):
            ap.error("--resume-transcript 与 --resume-row 须同时给出")
        if a.instances != 1 or a.reps != 1 or "," in (a.cells or "") or "," in a.arms:
            ap.error("续跑一次只能跑一条轨迹（--instances 1 --reps 1，单个档、单个臂）")
        _rows = [json.loads(x) for x in Path(a.resume_row).read_text(encoding="utf-8").splitlines() if x.strip()]
        _rows = [r for r in _rows if r.get("model_status") != "not_scored"]
        if not _rows:
            ap.error(f"{a.resume_row} 里没有判过分的结果行")
        resume = {
            "row": _rows[-1],
            "steps": [json.loads(x) for x in Path(a.resume_transcript).read_text(encoding="utf-8").splitlines() if x.strip()],
        }
        if resume["row"].get("batch_id") == a.batch_id:
            ap.error("续跑须用新的 --batch-id，否则逐步记录会覆盖原批次的记录")

    eval_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
    ).strip()

    cats = list(registry.DOMAINS) if a.all else [a.domain]
    out = Path(a.out) if a.out else REPO / "results" / f"runs-{a.model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    arms = [ARMS[ARM_ALIASES.get(x, x)] for x in a.arms.split(",")]
    # 推理预算：接受档位名或整数，两种表示都留着——客户端要整数，Responses API 要档位名
    _LEVELS = {"minimal": 0, "low": 1, "medium": 2, "high": 3, "max": 4, "xhigh": 5}
    if a.effort is not None and str(a.effort).lower() == "none":
        # 非推理型部署（gpt-4o / gpt-4.1 …）：请求里整个省掉 reasoning 参数，
        # 否则 Azure 直接 400 `unsupported_parameter`。记为 None 而不是某个档位，
        # 免得报表把「不支持推理」和「high」混成一格。
        effort_level, effort_name, effort_named = None, None, True
    elif a.effort is None:
        effort_level, effort_name, effort_named = None, "high", False
    else:
        try:  # 整数写法（旧 --thinking）
            effort_level = int(a.effort)
            effort_name = {v: k for k, v in _LEVELS.items()}.get(effort_level, "high")
            effort_named = False
        except ValueError:  # 档位名写法（旧 --reasoning-effort）
            effort_name = str(a.effort)
            if effort_name not in _LEVELS:
                ap.error(f"--effort 需为 {'/'.join(_LEVELS)} 或整数 0..4，收到 {effort_name!r}")
            effort_level = _LEVELS[effort_name]
            effort_named = True

    probe_at = ([int(x) for x in a.probe_at.replace(" ", "").split(",") if x]
                if a.probe_at else None)

    # 用来在结尾判断「这个 shard 到底跑了没有」——见文件末尾的非零退出。
    budget_skips: list[int] = []
    launched = 0

    with RunStore(out) as store:
        for cat in cats:
          for cell in parse_cells(cat, a.cells):
            cases = cases_for_cell(
                cat,
                cell,
                a.instances,
                a.seed_start,
                strict_seeds=a.strict_seeds,
                gate_output_budget=a.max_tokens if a.strict_seeds else None,
                offset=a.instance_start,
                variant=a.variant,
            )
            if not cases:
                print(f"[{cat}] 无实例，跳过")
                continue
            for d, system, tr in cases:
                difficulty = case_metadata(d, system, tr)
                parser_id = parser_contract(system)
                # 格名描述实例本身，而不是命令行旗标（见 registry.cell_of）
                cell_name = registry.cell_of(cat, d["knobs"]) or cell or str(d["steps"])
                # 运行期强制预算声明：判分通道装不进输出预算时，测到的是"打字长度"
                # 而不是执行能力（V2 护栏）。宁可跳过，不可悄悄超预算跑。
                # 只认**显式声明**：measured.output_budget 存的是闸门 d 的默认值，
                # 拿它当门槛会让每一次默认调用都被跳过（本条正是这样回归过一次）。
                need_budget = int((d["knobs"].get("extra") or {}).get("output_budget", 0))
                if need_budget and a.max_tokens < need_budget:
                    print(
                        f"[{cat}] 跳过 {d['instance_id'].split('/')[-1]}：该格声明需要 "
                        f"--max-tokens >= {need_budget}，当前 {a.max_tokens}"
                    )
                    budget_skips.append(need_budget)
                    continue
                for arm in arms:
                    for rep in range(a.rep_start, a.rep_start + a.reps):
                        effort = effort_name
                        think_level = effort_level
                        effective_provider = "mock" if a.model == "mock" else a.provider
                        cfg = {
                            "provider": effective_provider,
                            "model": a.model,
                            "thinking": think_level,
                            "reasoning_effort": (
                                effort_name
                                if (a.provider == "azure56" or effort_named)
                                else None
                            ),
                            "temperature": a.temperature,
                            "max_tokens": a.max_tokens,
                            **({"api_max_tokens": a.api_max_tokens} if a.api_max_tokens else {}),
                            "structured": a.structured,
                            "derive": a.derive,
                            "probe": not a.no_probe,
                            "probe_at": probe_at,
                            "mock_p": a.mock_p if a.model == "mock" else None,
                            "format_retries": a.format_retries,
                            "arm": arm.name,
                            "gen_ver": d["generator_version"],
                            "notation": d["knobs"]["notation"],
                            "eval_commit": eval_commit,
                            "parser_contract": parser_id,
                            # 跨域判分规则版本（eval/grading/channels.py::GRADING_RULES）；没有此键的记录是 g1
                            "grading_rules": GRADING_RULES,
                        }
                        config_id = sha256(canon(cfg))[:10]
                        run_key = make_run_key(
                            batch_id=a.batch_id,
                            instance_id=d["instance_id"],
                            arm_id=arm.name,
                            rep=rep,
                            config_id=config_id,
                        )
                        if not store.should_run(run_key):
                            print(
                                f"[{cat}] 跳过已完成 {d['instance_id'].split('/')[-1]} "
                                f"{arm.name} rep{rep} run_key={run_key}"
                            )
                            continue
                        store.mark_running(
                            run_key,
                            {
                                "batch_id": a.batch_id,
                                "instance_id": d["instance_id"],
                                "category": cat,
                                "cell": cell_name,
                                "arm": arm.name,
                                "rep": rep,
                                "config_id": config_id,
                            },
                        )
                        if a.model == "mock":
                            client = MockClient(a.mock_p, seed=rep, tag=f"{d['instance_id']}|{arm.name}")
                        elif a.provider == "tuzi":
                            client = OAIClient(
                                a.model,
                                think_level,
                                a.temperature if arm.k == 1 else max(0.7, a.temperature),
                                timeout_s=a.timeout,
                            )
                        elif a.provider == "azure56":
                            client = AzureResponsesClient(
                                a.model, reasoning_effort=effort, timeout_s=a.timeout
                            )
                        elif a.provider == "litellm":
                            client = LiteLLMClient(
                                a.model,
                                think_level,
                                a.temperature if arm.k == 1 else max(0.7, a.temperature),
                                timeout_s=a.timeout,
                            )
                        elif a.provider == "zhipu":
                            client = ZhipuClient(
                                a.model,
                                think_level,
                                a.temperature if arm.k == 1 else max(0.7, a.temperature),
                                timeout_s=a.timeout,
                            )
                        elif a.provider == "deepseek":
                            client = DeepSeekClient(
                                a.model,
                                think_level,
                                a.temperature if arm.k == 1 else max(0.7, a.temperature),
                                timeout_s=a.timeout,
                            )
                        elif a.provider == "local_chat":
                            client = LocalChatClient(
                                a.model,
                                think_level,
                                a.temperature if arm.k == 1 else max(0.7, a.temperature),
                                timeout_s=a.timeout,
                            )
                        else:
                            client = (GLMClient(
                                a.model,
                                think_level,
                                a.temperature if arm.k == 1 else max(0.7, a.temperature),
                                timeout_s=a.timeout,
                            ))
                        trs: list | None = [] if a.save_transcript else None
                        if resume is not None:
                            r0 = resume["row"]
                            for key, val in (("instance_id", d["instance_id"]), ("trace_sha256", d["trace_sha256"]),
                                             ("model", a.model), ("arm", arm.name), ("rep", rep)):
                                if r0.get(key) != val:
                                    raise SystemExit(f"续跑：原结果行的 {key}={r0.get(key)!r} 与本次 {val!r} 不一致")
                        rec = run_instance(
                            system, tr, arm, client, probe=not a.no_probe,
                            probe_at=probe_at, heartbeat=a.heartbeat,
                            seed=rep, max_tokens=a.api_max_tokens or a.max_tokens,
                            transcript=trs, format_retries=a.format_retries,
                            structured=a.structured, derive=a.derive,
                            stop_at_first_dev=a.stop_at_first_dev,
                            replay=resume["steps"] if resume is not None else None,
                        )
                        if resume is not None:
                            # 重放步的格式重问、空回复、截断计数沿用原记录（重放时没有调用模型）
                            n_rep = rec.resumed_from
                            rec.parse_fail = sorted({t for t in (r0.get("parse_fail") or []) if t <= n_rep}
                                                    | set(rec.parse_fail))
                            rec.empty_reply += int(r0.get("empty_reply") or 0)
                            rec.budget_exhausted += int(r0.get("budget_exhausted") or 0)
                        if trs is not None:
                            # Without the batch component, a later rerun of the
                            # same (instance, arm, rep) overwrites the only
                            # evidence available for parse-failure audits.
                            td = transcript_dir(a.batch_id)
                            td.mkdir(parents=True, exist_ok=True)
                            short = d["instance_id"].split("/")[-1]
                            # 文件名带模型：同一批次多个模型跑同一实例时，否则会互相覆盖
                            mtag = a.model.replace("/", "_")
                            (td / f"{cat}-{short}-{mtag}-{arm.name}-rep{rep}.jsonl").write_text(
                                "\n".join(json.dumps(x, ensure_ascii=False) for x in trs),
                                encoding="utf-8",
                            )
                        row = asdict(rec)
                        row.update(
                            schema_version=3,
                            eval_commit=eval_commit,
                            batch_id=a.batch_id,
                            category=cat,
                            seed=d["seed"],
                            generator_version=d["generator_version"],
                            trace_sha256=d["trace_sha256"],
                            parser_contract=parser_id,
                            grading_rules=GRADING_RULES,
                            all_correct_prefix=rec.all_correct_prefix,
                            thinking=think_level,
                            config=cfg,
                            config_id=config_id,
                            cell=cell_name,
                            cell_steps=d["steps"],
                            rep=rep,
                            change_rate=d["measured"]["change_rate"],
                            copy_forward_survives=d["measured"]["copy_forward_survives"],
                            **difficulty,
                            steps_observed=rec.observed_steps,
                            completion_status=(
                                "filtered"
                                if rec.error and "content_filter" in rec.error.lower()
                                else "interrupted"
                                if rec.incomplete
                                else "budget_exhausted"
                                if rec.budget_exhausted
                                else "complete"
                            ),
                            model_status=(
                                "not_scored"
                                if rec.error
                                else "unparseable"
                                if rec.parse_fail
                                else "incorrect"
                                if rec.first_dev is not None
                                else "correct"
                            ),
                            infra_status="failed" if rec.error else "ok",
                            served_models=sorted(getattr(client, "served_models", ()) or ()),
                            # 客户端自动降级（去掉 temperature、换参数名等）必须落盘：
                            # 论文要报每个模型实际用了什么采样设置
                            client_warnings=sorted(set(getattr(client, "warnings", []) or [])),
                        )
                        if resume is not None:
                            # usage / usd / wall_s 只含续跑部分；原轨迹（重放部分）的另记
                            row.update(
                                resume_source={
                                    "transcript": str(Path(a.resume_transcript)),
                                    "row": str(Path(a.resume_row)),
                                    "batch_id": r0.get("batch_id"),
                                    "eval_commit": r0.get("eval_commit"),
                                    "parser_contract": r0.get("parser_contract"),
                                    "grading_rules": r0.get("grading_rules", "g1"),
                                    "first_dev": r0.get("first_dev"),
                                },
                                usage_replayed=r0.get("usage"),
                                usd_replayed=r0.get("usd"),
                                wall_s_replayed=r0.get("wall_s"),
                                client_warnings_replayed=r0.get("client_warnings"),
                            )
                        job_status = (
                            "terminal_model_filter"
                            if rec.error and "content_filter" in rec.error.lower()
                            else "retryable_infra"
                            if rec.error
                            else "complete"
                        )
                        store.commit(run_key, row, status=job_status)
                        launched += 1
                        print(
                            f"[{cat}] {d['instance_id'].split('/')[-1]} {arm.name} rep{rep}: "
                            f"全对前缀={rec.all_correct_prefix}/{rec.steps} "
                            f"首偏={rec.first_dev} 恢复={rec.recovered} "
                            f"probe={'-' if rec.probe_ok is None else int(rec.probe_ok)} "
                            f"tok={rec.usage.get('completion_tok',0)+rec.usage.get('reasoning_tok',0)}"
                            + (f" 错误={rec.error}" if rec.error else "")
                        )
    print(f"\n-> {out}")
    if budget_skips and not launched:
        # 这个 shard 一条 run 都没跑，却曾经 `exit 0`。2026-08-13 有两整批（v43/v44）
        # 因为漏了 `--max-tokens` 全部空跑，而进度检查看到的是「进程退出、无报错」——
        # 于是「批次在跑」这句话在一小时里都是错的。**没产出就不能算成功。**
        raise SystemExit(
            f"[{'/'.join(sorted(set(str(x) for x in budget_skips)))}] "
            f"全部 {len(budget_skips)} 个实例都被输出预算闸门跳过，一条 run 都没跑。"
            f"当前 --max-tokens {a.max_tokens}，请按上面提示提高。"
        )


if __name__ == "__main__":
    main()
