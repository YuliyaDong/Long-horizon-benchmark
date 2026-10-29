"""机制叠加层：任务生成的第三层。

生成分三层（doc/dynamics-extension-plan.md）：

    第一层  规则族 RuleSpec          —— 语义（含反事实改写）
    第二层  随机 scaling  Knobs      —— 每步工作量 / 步数 / 状态宽度
    第三层  机制叠加 MechMix         —— 对**合适的**实例随机注入回退/回溯/循环/延迟/事件/乱序

第三层是随机的、按域可用性过滤的：`mech_mix` 给每个机制一个抽取概率，每个实例独立
抽一次，抽中的机制才在该实例里生效。**`mech_pin` 用于受控测量**（只开一个机制，与
纯顺序实例同参数对照）；`mech_mix` 用于发布版题库（一个混合分布）。

关键约定：实例元数据里记录的是**实测用量**（`mech_used`）而不是请求的概率——
抽中 undo 不等于轨迹里真的出现过 undo（例如日志一直是空的）。分析必须按实测切片。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .util import rng_for

# 机制名 -> (一句话说明, **已实现**该机制的域)
#
# ⚠️ 这张表只登记**真的实现了**的组合。2026-08-02 实测发现旧表里 20 个「域 × 机制」
# 组合中有 17 个只是声明：pin 上去、rate=1.0，动作流里根本不会出现该机制的 op，
# 于是「机制」这条难度轴实际上只存在于 `ledger` 一个域。空声明比没有更坏——它让
# 网格看起来是满的。`test_declared_mechanisms_are_actually_implemented` 现在守着这一点。
#
# 尚未实现、因此**不登记**的：`amend`（回溯改写）、`reorder`（乱序到达）在任何域都没有；
# `defer`/`undo`/`loop` 只有 ledger 有。要加回来必须连实现一起加。
MECHANISMS: dict[str, tuple[str, frozenset[str]]] = {
    "defer": ("延迟生效：动作效果 k 步后落地，状态带在飞队列",
              frozenset({"ledger", "codetrace"})),
    "undo": ("回退：撤销最近 k 笔已生效动作，已固化副作用不退",
             frozenset({"ledger", "codetrace"})),
    "loop": ("循环：重复最近若干条指令 n 轮", frozenset({"ledger", "codetrace"})),
    # 环境自行改状态：与 defer 是「异步」的两个方向——defer 是模型自己的动作延迟生效，
    # event 是环境自己动。announced 变体：动作文本在该步预告环境这一手。
    "event": ("定时事件：环境在预定步自行改状态（announced）",
              frozenset({"life", "mines", "othello", "weiqi"})),
}


@dataclass(frozen=True)
class MechMix:
    """机制叠加的配置。pin 优先于 mix（受控测量优先）。"""

    mix: dict[str, float] = field(default_factory=dict)  # 机制 -> 抽取概率
    pin: str | None = None  # 固定只开这一个机制
    fixed: tuple[str, ...] = ()  # 固定开启多个机制（受控组合实验）
    params: dict[str, Any] = field(default_factory=dict)  # 机制内部参数（rate/delay/depth...）

    @classmethod
    def from_extra(cls, extra: dict) -> "MechMix":
        return cls(
            mix=dict(extra.get("mech_mix") or {}),
            pin=extra.get("mech_pin"),
            fixed=tuple(extra.get("mech_set") or ()),
            params=dict(extra.get("mech_params") or {}),
        )


def resolve(domain: str, extra: dict, seed: int) -> dict[str, dict]:
    """决定这一个实例实际启用哪些机制。纯函数：同 (domain, extra, seed) 必然同结果。"""
    cfg = MechMix.from_extra(extra)
    avail = {m for m, (_d, doms) in MECHANISMS.items() if domain in doms}
    out: dict[str, dict] = {}

    if cfg.pin:
        if cfg.pin not in avail:
            raise ValueError(f"{domain} 不支持机制 {cfg.pin}")
        out[cfg.pin] = dict(cfg.params.get(cfg.pin, {}))
        return out

    if cfg.fixed:
        unknown = sorted(set(cfg.fixed) - avail)
        if unknown:
            raise ValueError(f"{domain} 不支持机制 {unknown}")
        for m in sorted(set(cfg.fixed)):
            out[m] = dict(cfg.params.get(m, {}))
        return out

    rng = rng_for(seed, "mech", domain)
    for m in sorted(cfg.mix):  # 排序保证抽取顺序稳定
        if m not in avail:
            continue  # 该域不支持则静默跳过（题库混合时很常见）
        if rng.random() < float(cfg.mix[m]):
            out[m] = dict(cfg.params.get(m, {}))
    return out


def describe(active: dict[str, dict]) -> str:
    """给实例元数据用的紧凑描述。"""
    return "+".join(sorted(active)) or "none"
