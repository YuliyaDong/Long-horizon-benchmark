"""协议格 (m, k, r, b) 与逐步执行。协议全在这里——加臂不改任何一道题。

| 旋钮 | 取值 | 含义 |
|---|---|---|
| m | "inf" / "wN" / "1" | 可见历史：全历史 / 滑窗 N / relay（失忆中继） |
| k | 1,3,5 | 每步独立采样数（多数票；MAKER 的 first-to-ahead-by-k 的简化实现） |
| r | "signature" / "snapshot" | 每步汇报（relay 下同时是唯一跨步信息通道） |
| b | None/int | 思考预算 |

约束：m="1"（relay）必须配 r="snapshot"——签名不是状态的充分统计量，无法承载状态。
"""

from __future__ import annotations

import time

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from eval.grading.channels import (
    MARK_SIG,
    MARK_STATE,
    extract_ints,
    extract_state,
    grade_probe,
    grade_signature,
    grade_state,
    parsed_signature,
)
from eval.runner.client import Usage
from eval.runner.delta import apply_delta, delta_instr
from task_generator.core.util import rng_for


@dataclass(frozen=True)
class Arm:
    m: str = "inf"  # "inf" | "wN" | "rN" (reset every N steps) | "1"
    k: int = 1
    r: str = "signature"  # "signature" | "snapshot" | "delta"
    b: int | None = None
    oracle_correct: bool = False

    def __post_init__(self):
        if (self.m == "1" or self.m.startswith("r")) and self.r not in ("snapshot", "delta"):
            raise ValueError("relay（m=1）或周期重置（m=rN）必须用 r=snapshot 或 r=delta：签名不足以承载状态")

    @property
    def name(self) -> str:
        s = f"m{self.m}-k{self.k}-r{self.r}"
        if self.b is not None:
            s += f"-b{self.b}"
        if self.oracle_correct:
            s += "-oracle"
        return s

    @property
    def reset_every(self) -> int | None:
        if self.m.startswith("r"):
            return int(self.m[1:])
        return None

    @property
    def window(self) -> int | None:
        if self.m == "inf" or self.m.startswith("r"):
            return None
        if self.m == "1":
            return 0
        return int(self.m[1:])


@dataclass
class RunRecord:
    instance_id: str
    domain: str
    arm: str
    model: str
    steps: int
    step_ok: list[bool] = field(default_factory=list)
    sample_ok: list[list[bool]] = field(default_factory=list)  # k>1 时每步各采样对错（估 ρ）
    first_dev: int | None = None  # 首次偏离步（1-indexed）
    recovered: int = 0  # 首偏后又答对的步数
    parse_fail: list[int] = field(default_factory=list)  # 格式不合规的步（非执行错误）
    step_diag: list[dict] = field(default_factory=list)  # 每步诊断：字段级 diff / 不变量（仅诊断）
    budget_exhausted: int = 0  # stop_reason=max_tokens 的步数：预算耗尽，非执行错误
    empty_reply: int = 0  # 回复为空（通常伴随预算耗尽）
    probe_step: int | None = None
    probe_ok: bool | None = None
    # 指定深度时的**逐个** probe 结果 [(步, 是否正确), ...]。默认随机一步的模式下这里
    # 只有一项，与上面两个字段一致 —— 老分析读 probe_step/probe_ok 的行为不变。
    probes: list = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    usd: float = 0.0
    # 整条 run 的墙钟秒数与实际观测步数。没有这两个数就答不了「并发到底买到了吞吐吗」——
    # 2026-08-05 我想比 30 流与 35 流的每步延迟，只能靠文件 mtime 粗估，量不出来。
    wall_s: float = 0.0
    error: str | None = None  # 仅致命错误：run 未跑完
    retry_error: int = 0  # 格式重问时的 API 失败次数（run 仍跑完，不影响判分）
    retry_error_last: str | None = None
    # 这条 run 是否在首偏处主动停止（`--stop-at-first-dev`）。**必须写进结果行**：
    # 否则下游会把「主动停在第 k 步」误读成基础设施删失，从而把它当成右删失处理。
    stopped_at_first_dev: bool = False
    # 续跑（`replay`）：前多少步用原轨迹记录的回复重放、没有调用模型。None = 普通运行。
    resumed_from: int | None = None

    @property
    def observed_steps(self) -> int:
        return len(self.step_ok)

    @property
    def incomplete(self) -> bool:
        """run 未跑完（报错/限流/额度耗尽）⇒ 结果右删失，绝不能当成满分。"""
        return len(self.step_ok) < self.steps

    @property
    def all_correct_prefix(self) -> int:
        """全对前缀长度。

        关键：未跑完的 run 只能记到**实际观测到的步数**为止。早先版本在
        first_dev is None 时直接返回 steps，于是一条第 3 步就 429 中断的 run
        被记成"满分 32/32"——这是最危险的一类 bug（静默把中断变成满分）。
        """
        if self.first_dev is not None:
            return self.first_dev - 1
        return len(self.step_ok)


DERIVE_INSTR = (
    "Before reporting the result, show the derivation item by item (for example, "
    "each cell, account, or transaction leg). Then give the required result block. "
    "Put the derivation before the result and do not omit it.\n"
)


def _report_instr(system, arm: Arm, derive: bool = False) -> str:
    if arm.r == "signature":
        body = (
            f"After the step, output one line:\n{MARK_SIG} <{system.signature_prompt()}>\n"
            + ("" if derive else "Do not output the full state or any explanation.")
        )
    elif arm.r == "delta":
        body = delta_instr(system.domain)
    else:
        body = (
            f"After the step, output:\n{MARK_STATE}\n"
            "<the complete resulting state in exactly the same format as the supplied state>\n"
            + ("" if derive else "Do not output any explanation.")
        )
    # 显式推导臂：厂商的 thinking 预算常常不可控（聚合器不透传 reasoning_effort），
    # 把串行计算搬到可见输出通道，才能让所有模型在**同一预算协议**下比较。
    return (DERIVE_INSTR + body) if derive else body


def step_type(domain: str, action: Any) -> str:
    """Stable, model-independent action class used by position experiments."""
    if action is None:
        return "generation"
    if isinstance(action, dict):
        if "op" in action:
            return str(action["op"])
        ops = action.get("ops")
        if isinstance(ops, list) and ops:
            kinds = sorted({str(x.get("k", "op")) for x in ops if isinstance(x, dict)})
            return "+".join(kinds) or "ops"
        if domain == "mines":
            return "click"
        if domain in ("weiqi", "othello"):
            return "move"
    return type(action).__name__.lower()


def run_position_step(
    system,
    trace,
    position: int,
    client,
    *,
    channel: str = "snapshot",
    max_tokens: int = 8192,
    structured: bool = False,
    derive: bool = False,
) -> dict:
    """Measure p_i in a fresh context using the oracle state at i-1.

    No earlier action, model answer, or chat turn is visible.  This estimates the
    intrinsic transition accuracy for the state distribution at trajectory
    position ``i``.  Comparing the product of these p_i values with a full-history
    trajectory's all-correct probability isolates loss caused by maintaining and
    conditioning on a long execution history.
    """
    messages, arm, before, truth, action = position_messages(
        system, trace, position, channel=channel, derive=derive
    )
    truth_rep = _truth_report(system, truth, arm)
    if hasattr(client, "set_truth"):  # 合成模型：注入必须在判分通道里可见
        client.set_truth(system, truth, channel)
    t0 = __import__("time").perf_counter()
    try:
        reply = client.chat(
            messages,
            max_tokens=max_tokens,
            oracle=truth_rep,
            marker="SIG" if channel == "signature" else "STATE",
            schema=out_schema(system, truth, arm) if structured else None,
        )
    except Exception as exc:  # preserve partial, resumable experiment files
        return {
            "ok": False,
            "parse_fail": False,
            "diag": {},
            "reply": "",
            "truth": truth_rep,
            "error": repr(exc),
            "stop_reason": None,
            "usage": Usage(wall_ms=(__import__("time").perf_counter() - t0) * 1000).__dict__,
            "step_type": step_type(system.domain, action),
            "action": system.render_action(action),
        }
    if channel == "signature":
        ok = grade_signature(reply.text, system.signature(truth))
        parse_fail = not parsed_signature(reply.text, len(system.signature(truth)))
        diag = {}
    else:
        ok, diag = grade_state(reply.text, system, truth)
        parse_fail = bool(diag.get("parse_fail"))
    from task_generator.core.budget import ntok

    return {
        "ok": ok,
        "parse_fail": parse_fail,
        "diag": diag,
        "reply": reply.text,
        "truth": truth_rep,
        "error": None,
        "stop_reason": reply.stop_reason,
        "usage": dict(reply.usage.__dict__),
        "step_type": step_type(system.domain, action),
        "action": system.render_action(action),
        "changed_fields": system.changed_fields(before, truth),
        "state_width": system.n_fields(before),
        "pre_state_tokens": ntok(system.render(before)),
        "truth_state_tokens": ntok(system.render(truth)),
        "action_tokens": ntok(system.render_action(action)),
        "pre_pending": len(before.get("pending", [])) if isinstance(before, dict) else 0,
        "pre_pending_legs": (
            sum(len(item[1]) for item in before.get("pending", []))
            if isinstance(before, dict)
            else 0
        ),
    }


def position_messages(
    system,
    trace,
    position: int,
    *,
    channel: str = "snapshot",
    derive: bool = False,
) -> tuple[list[dict], Arm, object, object, object]:
    """Build the exact fresh-context prompt used by ``run_position_step``.

    Filter diagnostics import this helper so their ablations start from the
    production prompt instead of a hand-copied approximation that can drift.
    """
    if not 1 <= position < len(trace.states):
        raise ValueError(f"position {position} outside 1..{len(trace.states)-1}")
    # This is a one-turn intervention, not a relay trajectory.  Use m=inf only
    # to select the reporting format; no history exists in ``messages``.
    arm = Arm(m="inf", k=1, r=channel)
    before, truth = trace.states[position - 1], trace.states[position]
    action = None if trace.actions is None else trace.actions[position - 1]
    messages = [
        {
            "role": "system",
            "content": (
                system.rules_prompt()
                + "\n\nYour task is to maintain the state step by step, following the rules exactly."
                + _report_instr(system, arm, derive)
            ),
        },
        {
            "role": "user",
            "content": (
                "Current state:\n"
                f"{system.render(before)}\n\n"
                f"Next action: {system.render_action(action)}\n"
                "Apply exactly this one action and report the resulting state."
            ),
        },
    ]
    return messages, arm, before, truth, action


def out_schema(system, state, arm: Arm) -> dict:
    """结构化输出的 JSON schema：签名通道锁死数组长度，快照通道锁死字符串。"""
    if arm.r == "signature":
        n = len(system.signature(state))
        return {
            "type": "object",
            "properties": {
                "sig": {"type": "array", "items": {"type": "integer"}, "minItems": n, "maxItems": n}
            },
            "required": ["sig"],
            "additionalProperties": False,
        }
    return {
        "type": "object",
        "properties": {"state": {"type": "string"}},
        "required": ["state"],
        "additionalProperties": False,
    }


def _truth_report(system, state, arm: Arm) -> str:
    if arm.r == "signature":
        return " ".join(str(x) for x in system.signature(state))
    return system.render(state)


def _assistant(text: str, meta: dict | None) -> dict:
    """放回历史的助手消息；meta 是端点要求原样传回的字段（如 Gemini 的 thought signature）。"""
    return {"role": "assistant", "content": text, **(meta or {})}


def run_instance(
    system,
    trace,
    arm: Arm,
    client,
    *,
    probe: bool = True,
    probe_at: "list[int] | None" = None,
    heartbeat: int = 0,
    seed: int = 0,
    max_tokens: int = 8192,
    transcript: list | None = None,
    format_retries: int = 1,
    structured: bool = False,
    derive: bool = False,
    stop_at_first_dev: bool = False,
    replay: list[dict] | None = None,
) -> RunRecord:
    """逐步运行一条轨迹。

    `replay`：原轨迹的逐步记录（transcript 行）。前 len(replay) 步不调用模型，把记录里的
    回复原样放回历史并用当前判分器重判；之后的步正常调用。用于判分规则修正后，从原来
    首错即停的位置接着跑（scripts/run.py --resume-transcript）。要求：重放的每一步动作、
    参考状态与记录一致，且在当前判分器下都判对；只支持 k=1、无 probe、
    回复不带端点字段（Gemini 的 thought signature 记录里没有，不能重放）。
    """
    _t0 = time.monotonic()
    states, actions = trace.states, trace.actions
    steps = len(states) - 1
    rec = RunRecord(trace.instance_id, system.domain, arm.name, getattr(client, "model", "?"), steps)
    rec.stopped_at_first_dev = stop_at_first_dev
    if replay:
        if arm.k != 1 or arm.oracle_correct or arm.window == 0 or arm.r == "signature":
            raise ValueError("replay 只支持 k=1、全历史/滑窗的快照臂")
        if probe or probe_at:
            raise ValueError("replay 不支持 probe")
        if len(replay) >= steps:
            raise ValueError(f"replay 有 {len(replay)} 步，轨迹只有 {steps} 步：没有可续跑的步")
        rec.resumed_from = len(replay)
    total = Usage()
    # probe = 在某一步额外问一个**单字段读取**问题（它和这一步的动作合并在同一条消息里，
    # 不额外加轮次）。默认随机挑一步；`probe_at` 指定深度是为了做「同一上下文深度上，
    # 读得出来 vs 算得对」的对照 —— 随机挑的结果是 246 条 oracle run 里深度 ≥60 的**一条都没有**。
    rng = rng_for(seed, "probe_pick", trace.instance_id)
    if probe_at:
        probe_steps = {int(x) for x in probe_at if 1 <= int(x) <= steps}
    else:
        probe_steps = {rng.randrange(1, steps + 1)} if probe else set()
    rec.probe_step = min(probe_steps) if probe_steps else None

    sys_msg = {
        "role": "system",
        "content": (
            system.rules_prompt()
            + "\n\nYour task is to maintain the state step by step, following the rules exactly."
            + _report_instr(system, arm, derive)
        ),
    }
    history: list[dict] = []
    carried = system.render(states[0])  # relay 的寄存器内容（文本原样）
    carried_state = states[0]  # delta 通道下程序维护的模型当前状态（绝不泄露真值）

    def _grade_reply(txt: str, truth_s, prev_s) -> tuple[bool, dict]:
        if arm.r == "signature":
            return grade_signature(txt, system.signature(truth_s)), {}
        if arm.r == "delta":
            patched = apply_delta(system, carried_state, txt)
            if patched is None:
                return False, {"parse_fail": True}
            return grade_state(patched, system, truth_s, prev_s)
        return grade_state(txt, system, truth_s, prev_s)

    for t in range(1, steps + 1):
        if heartbeat and t % heartbeat == 1 and t > 1:
            # 心跳：`run.py` 原来只在**整条 run 跑完**时才打印一行，于是「跑得慢」与
            # 「卡死了」在外面看起来一模一样 —— 日志 0 行、进程还在、结果文件为空。
            # 2026-08-13 因此判断错两次（v43/v44 全被闸门跳过、`gpt-5.4-pro` 89 分钟 0 产出）。
            print(f"  ·· {trace.instance_id.split('/')[-1]} {arm.name} 第 {t}/{steps} 步"
                  f"（首错 {rec.first_dev}，已用 {time.monotonic() - _t0:.0f}s）", flush=True)
        a = None if actions is None else actions[t - 1]
        act_txt = system.render_action(a)
        truth_state = states[t]
        prev_state = states[t - 1] if t >= 1 else None   # 给 field_diff 分「多碰」/「改错」/「没动」
        truth_rep = _truth_report(system, truth_state, arm)
        if hasattr(client, "set_truth"):  # 合成模型：注入必须在判分通道里可见
            client.set_truth(system, truth_state, arm.r)

        if arm.window == 0:  # relay：每步全新上下文，只带寄存器
            user = (
                f"Current state:\n{carried}\n\nNext action: {act_txt}\n"
                + (
                    "Output only DELTA: for this one action."
                    if arm.r == "delta"
                    else "Output the complete state after applying this one action."
                )
            )
            msgs = [sys_msg, {"role": "user", "content": user}]
        else:
            is_reset = arm.reset_every is not None and (t - 1) % arm.reset_every == 0
            if is_reset:
                history.clear()
            if t == 1:
                user = (
                    f"Initial state:\n{system.render(states[0])}\n\nFirst action: {act_txt}\n"
                    "Report the result after applying it."
                )
            elif is_reset:
                user = (
                    f"Current state:\n{carried}\n\nNext action: {act_txt}\n"
                    + (
                        "Output only DELTA: for this one action."
                        if arm.r == "delta"
                        else "Output the complete state after applying this one action."
                    )
                )
            elif arm.r == "delta":
                user = (
                    f"Current state (after applying your previous patch):\n"
                    f"{system.render(carried_state)}\n\nNext action: {act_txt}"
                )
            else:
                user = f"Next action: {act_txt}"
            history.append({"role": "user", "content": user})
            msgs = [sys_msg] + history
            if arm.window is not None:
                # 滑窗按**步**算：保留最近 arm.window 个完整历史步 + 当前步的 user 消息。
                # 因为上面已把当前 user 追加进 history，取 -(per_step * arm.window + 1)
                # 才能保证切出来的第一条历史消息始终是 user 角色，而不是 assistant。
                per_step = 4 if arm.oracle_correct else 2
                msgs = [sys_msg] + history[-(per_step * arm.window + 1) :]

        if t in probe_steps:
            # ⚠️ 默认（随机一步）模式必须继续用 `"probe_q"` 这个键：换成带步号的键会让
            # 同一个 seed 重放出**不同的问题**，静默改掉已记录 run 的可复现性。
            # 只有多点 probe 才需要每步不同的问题，否则四个深度会问同一个格子。
            qkey = f"probe_q{t}" if probe_at else "probe_q"
            q, qa = system.probe(truth_state, rng_for(seed, qkey, trace.instance_id))
            msgs = msgs[:-1] + [
                {"role": "user", "content": msgs[-1]["content"] + f"\nAlso answer: {q}\nGive ANS: <answer> on a separate line."}
            ]

        if replay and t <= len(replay):
            # ---- 重放：用记录的回复，不调用模型 ----
            r0 = replay[t - 1]
            if r0.get("t") != t or r0.get("action") != act_txt or r0.get("truth") != truth_rep:
                raise ValueError(f"replay 第 {t} 步与重建的实例不一致（步号、动作或参考状态）")
            ok, step_info = grade_state(r0["reply"], system, truth_state, prev_state)
            if not ok:
                raise ValueError(f"replay 第 {t} 步在当前判分器下判错，不能从它之后续跑")
            rec.step_ok.append(ok)
            if step_info:
                rec.step_diag.append({"t": t, **step_info})
            if transcript is not None:
                transcript.append({**r0, "ok": ok, "ok_original": r0.get("ok"), "replayed": True})
            history.append(_assistant(r0["reply"], None))
            continue

        # ---- k 次独立采样 + 多数票 ----
        replies, sample_ok = [], []
        metas: list = []  # 每个采样随回复放回历史的端点字段（Gemini thought signature）
        reasonings: list[str | None] = []
        step_info: dict = {}
        step_use: list[dict] = []  # 每次采样的用量：查"这一步到底推理没有"要靠它
        for j in range(arm.k):
            try:
                rp = client.chat(
                    msgs,
                    max_tokens=max_tokens,
                    oracle=truth_rep,
                    marker="SIG" if arm.r == "signature" else "STATE",
                    schema=out_schema(system, truth_state, arm) if structured else None,
                )
            except Exception as e:
                rec.error = f"step{t}: {e!r}"
                # 出错前已经花掉的费用也要记：否则接口失败的轨迹在结果行里是 $0
                # （2026-11-02：6 条 Gemini 级联档超出上下文上限，实际花了 $213，结果行全是 0）
                rec.usage = dict(total.__dict__)
                rec.usd = total.usd(rec.model)
                rec.wall_s = round(time.monotonic() - _t0, 2)
                return rec
            total.add(rp.usage)
            step_use.append(
                {
                    "in": rp.usage.prompt_tok,
                    "out": rp.usage.completion_tok,
                    "reason": rp.usage.reasoning_tok,
                    "cached": rp.usage.cached_tok,
                    "usd": round(rp.usage.cost_usd, 6),
                    "ms": round(rp.usage.wall_ms),
                    "stop": getattr(rp, "stop_reason", None),
                }
            )
            if getattr(rp, "stop_reason", None) == "max_tokens":
                rec.budget_exhausted += 1
            if not rp.text.strip():
                rec.empty_reply += 1
            replies.append(rp.text)
            metas.append(getattr(rp, "meta", None))
            reasonings.append(getattr(rp, "reasoning", None))
            ok_s, info_s = _grade_reply(rp.text, truth_state, prev_state)
            sample_ok.append(ok_s)
            step_info = info_s
        if arm.k > 1:
            if arm.r == "signature":
                keys = [str(extract_ints(x)) for x in replies]
            elif arm.r == "delta":
                keys = [apply_delta(system, carried_state, x) or "" for x in replies]
            else:
                keys = [extract_state(x) for x in replies]
            win = Counter(keys).most_common(1)[0][0]
            pick = keys.index(win)
        else:
            pick = 0
        def _fmt_ok(txt: str) -> bool:
            """格式是否合规。

            快照臂必须用**判分器真正用的解析器**：行数启发式两个方向都错——
            行数对但内容是散文会被判为"格式合规"（正是 07-30 那 99 个不可解析状态
            的形态），而正确答案多一行 "(done)" 反被判为格式失败并白烧一次重问。
            """
            if arm.r == "signature":
                return parsed_signature(txt, len(system.signature(truth_state)))
            return not _grade_reply(txt, truth_state, prev_state)[1].get("parse_fail")

        # 格式不合规 ⇒ 带提醒重问（同一步）。格式问题不该冒充执行错误，
        # 但也不能默默修好：无论是否重问成功，都记一次 parse_fail。
        for _ in range(format_retries):
            if _fmt_ok(replies[pick]):
                break
            if t not in rec.parse_fail:  # 按步计，不按重试次数计
                rec.parse_fail.append(t)
            reminder = {
                "role": "user",
                "content": (
                    "The previous response had the wrong format. Output only the required format, "
                    "with no explanation."
                    + _report_instr(system, arm, derive)
                ),
            }
            try:
                rp = client.chat(
                    msgs + [_assistant(replies[pick], metas[pick]), reminder],
                    max_tokens=max_tokens,
                    oracle=truth_rep,
                    marker="SIG" if arm.r == "signature" else "STATE",
                    schema=out_schema(system, truth_state, arm) if structured else None,
                )
            except Exception as e:
                # 这一步仍有原始回复可判，run 会跑完 ⇒ 不能写进 rec.error
                # （下游按 error 整条丢弃），只计数。
                rec.retry_error += 1
                rec.retry_error_last = f"step{t}-fmt: {e!r}"
                break
            total.add(rp.usage)
            step_use.append(
                {
                    "in": rp.usage.prompt_tok,
                    "out": rp.usage.completion_tok,
                    "reason": rp.usage.reasoning_tok,
                    "cached": rp.usage.cached_tok,
                    "usd": round(rp.usage.cost_usd, 6),
                    "ms": round(rp.usage.wall_ms),
                    "stop": getattr(rp, "stop_reason", None),
                    "retry": True,
                }
            )
            if getattr(rp, "stop_reason", None) == "max_tokens":
                rec.budget_exhausted += 1
            if not rp.text.strip():
                rec.empty_reply += 1
            replies[pick] = rp.text
            metas[pick] = getattr(rp, "meta", None)
            reasonings[pick] = getattr(rp, "reasoning", None)
            sample_ok[pick] = _grade_reply(rp.text, truth_state, prev_state)[0]
        fmt_ok = _fmt_ok(replies[pick])
        if not fmt_ok and t not in rec.parse_fail:
            rec.parse_fail.append(t)
        # 定稿：对**中选**采样重判一次，让 ok 与 step_diag 同源。
        # 原先 step_info 取的是 k 次采样里最后一个（未必是多数票胜者），
        # 且格式重问后不刷新 ⇒ 诊断与判分可能来自两份不同的回复。
        ok, step_info = _grade_reply(replies[pick], truth_state, prev_state)
        sample_ok[pick] = ok
        rec.step_ok.append(ok)
        if step_info:
            rec.step_diag.append({"t": t, **step_info})
        if arm.k > 1:
            rec.sample_ok.append(sample_ok)
        if not ok and rec.first_dev is None:
            rec.first_dev = t
        if ok and rec.first_dev is not None:
            rec.recovered += 1

        if t in probe_steps:
            hit = grade_probe(replies[pick], qa)
            rec.probes.append([t, bool(hit)])
            if t == rec.probe_step:
                rec.probe_ok = hit

        if transcript is not None:  # 逐步留痕：调试与论文定性例子都需要
            tx_row = {
                "t": t,
                "action": act_txt,
                "truth": truth_rep,
                "reply": replies[pick],
                "ok": ok,
                "samples": sample_ok if arm.k > 1 else None,
                "usage": step_use,
            }
            if reasonings[pick]:
                tx_row["reasoning"] = reasonings[pick]
            transcript.append(tx_row)

        if stop_at_first_dev and rec.first_dev is not None:
            # 只做形状/断裂点估计时，首偏之后的步不携带信息：首错是吸收态，
            # 而生存分析用的只有「首次偏离步」。200 步的 run 中位第 69 步断裂，
            # 停下来能省掉约 2/3 的调用。
            #
            # ⚠️ 代价是**放弃恢复率与吸收态例外**那类分析（weiqi 提子、ledger undo
            # 能抹掉分歧，见 doc/cross-task-invariants-2026-08-04.md §五）。所以这是
            # 显式开关、默认关，并且**写进结果行**（`stopped_at_first_dev`），
            # 让下游分析能看出这条 run 为什么在第 k 步结束——否则会被误当成基础设施删失。
            # ⚠️ break 必须在 transcript 追加**之后**：否则首偏那一步——恰恰是唯一想看的
            # 那一步——不会留痕。我第一版放在前面，于是「第 1 步就断」的 run 存出来的
            # transcript 是 0 字节，白查了一轮。
            break


        # ---- 下一步的携带内容 ----
        if arm.oracle_correct:
            carried = system.render(truth_state)
            carried_state = truth_state
            if arm.window != 0:
                history.append(_assistant(replies[pick], metas[pick]))
                history.append(
                    {"role": "user", "content": f"Correction: the true resulting state is\n{system.render(truth_state)}"}
                )
                history.append({"role": "assistant", "content": "Correction acknowledged."})
        else:
            if arm.r == "delta":
                patched = apply_delta(system, carried_state, replies[pick])
                if patched is not None:
                    parsed_next = system.parse_state(extract_state(patched))
                    if parsed_next is not None:
                        carried_state = parsed_next
                        carried = system.render(carried_state)
            if arm.window == 0:
                if arm.r != "delta":
                    got = extract_state(replies[pick])
                    carried = got if got else carried  # 空回复则沿用旧寄存器
            else:
                if arm.reset_every is not None and arm.r != "delta":
                    got = extract_state(replies[pick])
                    carried = got if got else carried
                history.append(_assistant(replies[pick], metas[pick]))

    rec.usage = dict(total.__dict__)
    rec.usd = total.usd(rec.model)
    rec.wall_s = round(time.monotonic() - _t0, 2)
    return rec
