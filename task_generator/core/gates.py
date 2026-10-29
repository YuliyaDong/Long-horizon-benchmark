"""九道生成期闸门（spec §7）。每实例都跑，不过即丢。

c 与 e 是最容易漏也最致命的两个：一个让抄写得分，一个让步数免费送。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .interfaces import Knobs, Measured, TaskGenerator, TransitionSystem
from .util import canon, rng_for

# 默认输出预算（token）。闸门 d 要求主通道在 steps_max 上余量 >= 2x。
DEFAULT_OUTPUT_BUDGET = 32_768
HEADROOM = 2.0
MAX_MISS = 0.05  # 闸门 h：签名通道对每个扰动族的漏检率上限


@dataclass
class GateResult:
    passed: dict[str, bool]
    notes: dict[str, str]

    @property
    def ok(self) -> bool:
        return all(self.passed.values())


def run_gates(
    gen: TaskGenerator,
    system: TransitionSystem,
    seed: int,
    knobs: Knobs,
    rule: Any,
    states: list[Any],
    actions: list[Any] | None,
    measured: Measured,
    digest: str,
    *,
    alt_rollouts: int = 3,
    output_budget: int = DEFAULT_OUTPUT_BUDGET,
) -> GateResult:
    passed: dict[str, bool] = {}
    notes: dict[str, str] = {}

    # a 确定性：同 seed 重放两次逐位相同
    try:
        sys2 = gen.build(seed, knobs, rule)
        acts2 = gen.actions(sys2, seed, knobs)
        st2 = [sys2.initial()]
        for i in range(len(states) - 1):
            st2.append(sys2.step(st2[-1], None if acts2 is None else acts2[i]))
        from .trace import Trace

        d2 = Trace(system.domain, "x", st2, acts2, []).digest()
        passed["a"] = d2 == digest
        notes["a"] = "" if passed["a"] else "重放摘要不一致：生成器不纯"
    except Exception as e:  # pragma: no cover
        passed["a"], notes["a"] = False, f"重放异常 {e!r}"

    # b oracle 正确性：step 与 step_alt（不同算法）在主轨迹 + 额外随机轨迹上一致
    try:
        bad = 0
        for i in range(len(states) - 1):
            a = None if actions is None else actions[i]
            if canon(system.step(states[i], a)) != canon(system.step_alt(states[i], a)):
                bad += 1
        for r in range(alt_rollouts):
            rng = rng_for(seed, "gate_b", str(r))
            s = system.initial()
            for _ in range(min(24, len(states) - 1)):
                acts = system.affordances(s)
                a = rng.choice(acts) if acts else None
                s1, s1b = system.step(s, a), system.step_alt(s, a)
                if canon(s1) != canon(s1b):
                    bad += 1
                s = s1
        passed["b"] = bad == 0
        notes["b"] = "" if bad == 0 else f"{bad} 步与第二实现不一致"
    except Exception as e:
        passed["b"], notes["b"] = False, f"交叉验证异常 {e!r}"

    # c 抄写基线：copy_forward_survives <= 1
    passed["c"] = measured.copy_forward_survives <= 1
    notes["c"] = "" if passed["c"] else f"抄上一步可存活 {measured.copy_forward_survives} 步"

    # d 预算：**该域声明的头条通道**在 steps_max 上余量 >= 2x。
    # 动态账本和 fs 的紧凑签名是有损投影，必须按完整快照算预算；
    # 否则会出现“廉价通道过门，真正判分通道爆预算”的测量漏洞。
    headline = getattr(system, "headline_channel", "signature")
    budget_channel = "snapshot" if headline == "exact" else "signature"
    need = measured.tok_per_step[budget_channel] * (len(states) - 1)
    # 预算可由格显式声明：有些格（fs 的递归大树）本来就需要更大的输出预算。
    # 声明出来 + 运行期强制（scripts/run.py 会拒绝低于声明值的 --max-tokens），
    # 比悄悄放宽闸门或悄悄超预算跑都好。
    budget = int((knobs.extra or {}).get("output_budget", output_budget))
    measured.output_budget = budget
    passed["d"] = need * HEADROOM <= budget
    notes["d"] = f"{budget_channel} 需 {need} tok，预算 {budget}"
    if not passed["d"]:
        notes["d"] += "（余量不足 2x）"

    # e 无捷径：自治系统的轨迹不得进入周期/静止（否则后续步数是白送的）。
    # 动作驱动系统的状态回访不是捷径——动作序列不同，模型仍须逐步计算。
    autonomous = bool(getattr(system, "autonomous", False))
    if autonomous:
        passed["e"] = measured.cycle_detected_at is None and measured.mean_changed_fields > 0
        notes["e"] = "" if passed["e"] else f"第 {measured.cycle_detected_at} 步进入周期/静止"
    else:
        passed["e"] = measured.mean_changed_fields > 0
        notes["e"] = "动作驱动：仅检查非 no-op"

    # f 变更率：min>0 且（若给了目标）落在 [0.5x, 2x] 带内
    ok_f = measured.min_changed_fields > 0
    if knobs.change_rate_target > 0:
        lo, hi = 0.5 * knobs.change_rate_target, 2.0 * knobs.change_rate_target
        ok_f = ok_f and lo <= measured.change_rate <= hi
        notes["f"] = f"change_rate={measured.change_rate:.3f} 目标带 [{lo:.3f},{hi:.3f}]"
    else:
        notes["f"] = f"change_rate={measured.change_rate:.3f}"
    passed["f"] = ok_f

    # h 检出率：签名通道必须能区分"模型真实会犯的错误状态"与真值。
    # 通道够不够用要靠测量而不是判断——此前 gol/othello/go/minesweeper 的行内换位
    # 100% 漏检、fs 连 chmod 都判不到，就是没有这道闸门的后果。
    try:
        from .perturb import miss_rates

        rng = rng_for(seed, "gate_h")
        mid = states[len(states) // 2]
        mr = {k: v for k, v in miss_rates(system, mid, rng).items() if v == v}  # 去掉 nan
        worst = max(mr.values()) if mr else 0.0
        measured.sig_miss = {k: round(v, 4) for k, v in mr.items()}
        headline = getattr(system, "headline_channel", "signature")
        passed["h"] = (worst <= MAX_MISS) or headline == "exact"
        notes["h"] = "漏检率 " + " ".join(f"{k}={v:.0%}" for k, v in sorted(mr.items()))
        if worst > MAX_MISS:
            notes["h"] += (
                f"（超上限 {MAX_MISS:.0%}；该域声明 headline_channel=exact，签名仅作筛查）"
                if headline == "exact" else f"（超过上限 {MAX_MISS:.0%}）"
            )
    except Exception as e:  # noqa: BLE001
        passed["h"], notes["h"] = False, f"检出率测量异常 {e!r}"

    # i 解析往返：parse_state(render(s)) 必须等于 gradable(s)，对轨迹上每个 s 成立。
    # 头条判分是"解析回状态再比规范序列化"，解析器一旦与渲染不一致，所有判定都失真。
    try:
        from .util import gradable_of

        bad_i = 0
        for st_ in states:
            got = system.parse_state(system.render(st_))
            if got is None or canon(got) != canon(gradable_of(system, st_)):
                bad_i += 1
        passed["i"] = bad_i == 0
        notes["i"] = "" if not bad_i else f"{bad_i}/{len(states)} 个状态往返不一致"
    except Exception as e:  # noqa: BLE001
        passed["i"], notes["i"] = False, f"往返自检异常 {e!r}"

    # g 不变量：全程成立
    try:
        for s in states:
            system.invariants(s)
        passed["g"], notes["g"] = True, ""
    except Exception as e:
        passed["g"], notes["g"] = False, f"不变量违反 {e!r}"

    return GateResult(passed, notes)
