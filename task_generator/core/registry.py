"""域注册表 + 每域的复杂度格（先导用 easy/mid/hard 三格）。

`domain` 字段是唯一权威；category 是 benchmark/ 下的目录名。
"""

from __future__ import annotations

import importlib
from typing import Any

from .interfaces import Knobs

# category -> (module, domain)
DOMAINS: dict[str, str] = {
    "life": "task_generator.life",
    "ledger": "task_generator.ledger",
    "filesys": "task_generator.filesys",
    "codetrace": "task_generator.codetrace",
    "mines": "task_generator.mines",
    "othello": "task_generator.othello",
    "weiqi": "task_generator.weiqi",
    "s5perm": "task_generator.s5perm",
}

# 旧名 -> 新名。命令行与旧结果文件都还能用旧名（打一次弃用提示）。
DOMAIN_ALIASES: dict[str, str] = {
    "gol": "life",
    "minesweeper": "mines",
    "go": "weiqi",
    "fs_terminal": "filesys",
    "fs": "filesys",
    "code_exec": "codetrace",
    "s5_kernel": "s5perm",
    "s5": "s5perm",
}

# 复杂度格：state_width / change_rate / chain_depth 三条轴上的三个点
CELLS: dict[str, dict[str, Knobs]] = {
    "life": {
        "w2s64": Knobs(steps_max=64, state_width=144, change_rate_target=0.15, extra={"h": 12, "w": 12, "density": 0.38}),
        "w0s64": Knobs(steps_max=64, state_width=36, change_rate_target=0.18, extra={"h": 6, "w": 6, "density": 0.38}),
        "w0s20": Knobs(steps_max=20, state_width=36, change_rate_target=0.18, extra={"h": 6, "w": 6, "density": 0.35}),
        "w1s24": Knobs(steps_max=24, state_width=64, change_rate_target=0.18, extra={"h": 8, "w": 8, "density": 0.35}),
        "w2s24": Knobs(steps_max=24, state_width=144, change_rate_target=0.15, extra={"h": 12, "w": 12, "density": 0.35}),
        "w3s24": Knobs(steps_max=24, state_width=256, change_rate_target=0.15, extra={"h": 16, "w": 16, "density": 0.38}),
    },
    "ledger": {
        "w0s24": Knobs(steps_max=24, state_width=7, chain_depth=1, extra={"n_accounts": 3}),
        "w1s32": Knobs(steps_max=32, state_width=9, chain_depth=1, extra={"n_accounts": 4}),
        "w2s32": Knobs(steps_max=32, state_width=13, chain_depth=2, extra={"n_accounts": 6}),
        "w3s32": Knobs(steps_max=32, state_width=17, chain_depth=3, extra={"n_accounts": 8}),
    },
    "filesys": {
        "w0s16": Knobs(steps_max=16, state_width=9, chain_depth=1),
        "w1s24": Knobs(steps_max=24, state_width=12, chain_depth=1),
        "w2s32": Knobs(steps_max=32, state_width=20, chain_depth=1),
        "w3s40": Knobs(steps_max=40, state_width=30, chain_depth=1,
                       # 快照 573 tok/步 × 40 步 = 22,920；闸门 d 2x 余量需 45,840
                       extra={"output_budget": 65536}),
    },
    "codetrace": {
        "w0s20": Knobs(steps_max=20, state_width=3, chain_depth=1, extra={"nvars": 3}),
        "w1s32": Knobs(steps_max=32, state_width=4, chain_depth=1, extra={"nvars": 4}),
        "w2s32": Knobs(steps_max=32, state_width=6, chain_depth=2, extra={"nvars": 6}),
        "w3s32": Knobs(steps_max=32, state_width=8, chain_depth=3, extra={"nvars": 8}),
    },
    "mines": {
        "w0s12": Knobs(steps_max=12, state_width=36, extra={"h": 6, "w": 6, "mine_density": 0.3}),
        "w1s20": Knobs(steps_max=20, state_width=64, extra={"h": 8, "w": 8, "mine_density": 0.3}),
        "w2s24": Knobs(steps_max=24, state_width=100, extra={"h": 10, "w": 10, "mine_density": 0.28}),
        "w3s24": Knobs(steps_max=24, state_width=144, extra={"h": 12, "w": 12, "mine_density": 0.25}),
    },
    "othello": {
        "w0s12": Knobs(steps_max=12, state_width=37, extra={"n": 6}),
        "w1s20": Knobs(steps_max=20, state_width=37, extra={"n": 6}),
        "w2s28": Knobs(steps_max=28, state_width=65, extra={"n": 8}),
        "w3s36": Knobs(steps_max=36, state_width=65, extra={"n": 8, "prefer_high_flips": True}),
    },
    "weiqi": {
        "w0s16": Knobs(steps_max=16, state_width=28, extra={"n": 5}),
        "w1s24": Knobs(steps_max=24, state_width=52, extra={"n": 7}),
        "w2s32": Knobs(steps_max=32, state_width=84, extra={"n": 9}),
        "w3s48": Knobs(steps_max=48, state_width=84, extra={"n": 9, "prefer_captures": True}),
    },
    "s5perm": {
        "w0s12": Knobs(steps_max=12, state_width=5),
        "w1s24": Knobs(steps_max=24, state_width=5),
        "w2s48": Knobs(steps_max=48, state_width=5),
        "w3s96": Knobs(steps_max=96, state_width=5),
    },
}


# 每格所需的 **eval 输出预算**，声明在 `Knobs` 之外。
#
# 为什么不放进 `knobs.extra`：`instance_id` 与 `difficulty_spec_id` 都对 knobs 取哈希，
# 而有些格的结果已经冻结（confirmation v2 的 300 条 run 与其 manifest）。把预算写进 knobs
# 会改掉这些身份，等于让已记录的实验对不上号。预算是**评测侧参数**，不是任务难度的一部分，
# 本来也不该进任务身份。
#
# 闸门 d 要求主通道在 steps_max 上有 2x 余量。这里记的是满足该规则所需的预算。
EVAL_BUDGET: dict[str, dict[str, int]] = {
    # seeds 2000-2029 里有 6 个超过 65,536（最大 seed 2025 需 69,120）。
    # 冻结的 experiments/gpt56-confirmation-v2.json 自称「65536 使所有预注册 seed 通过闸门 d」，
    # 这句话对 6/30 个 seed 不成立——详见 doc/data-inventory.md。
    "ledger": {"w4s24+defer,undo,loop": 131072},
}


def eval_budget(domain: str, cell: str | None, default: int = 32768) -> int:
    """该格声明的 eval 输出预算；未声明则用默认值。"""
    if cell is None:
        return default
    return EVAL_BUDGET.get(resolve_domain(domain), {}).get(cell, default)


def get(category: str) -> Any:
    mod = importlib.import_module(DOMAINS[resolve_domain(category)])
    return mod.GEN


def rule_for(category: str, variant: str = "default") -> Any:
    gen = get(category)
    if variant == "default":
        return gen.default_rule
    if variant == "counterfactual":
        return getattr(gen, "counterfactual_rule", gen.default_rule)
    variants = getattr(gen, "variants", {})
    return variants.get(variant, gen.default_rule)

# ---------------------------------------------------------------------------
# 三级阶梯（2026-07-29 重建）：难度 = **每步工作量**（变更字段数），步数刻意固定，
# 让「单步复杂度」与「轨迹长度」成为两条独立的轴。
# 旧标签（tiny/mid/mid_long/...）保留以便旧数据仍可解析，但新扫描只用 easy/medium/hard。
# 重建原因：旧阶梯只加步数与状态宽度，每步实际计算量几乎不变，于是 7 个模型在
# code_exec/ledger 的 hard 上 p̂ = 0.97–1.00 全部触顶。
# ---------------------------------------------------------------------------
LADDER3: dict[str, dict[str, Knobs]] = {
    "life": {  # 唯一天生有梯度的域：宽度一涨，每步扫盘量跟着涨
        "w1s24": Knobs(steps_max=24, state_width=64, change_rate_target=0.20, extra={"h": 8, "w": 8, "density": 0.35}),
        "w2s24": Knobs(steps_max=24, state_width=144, change_rate_target=0.16, extra={"h": 12, "w": 12, "density": 0.35}),
        "w3s24": Knobs(steps_max=24, state_width=256, change_rate_target=0.16, extra={"h": 16, "w": 16, "density": 0.38}),
    },
    "ledger": {  # 链深 = 一条指令的分腿数，前一腿结果影响后一腿
        "w1s24": Knobs(steps_max=24, state_width=9, chain_depth=1, extra={"n_accounts": 4}),
        "w2s24": Knobs(steps_max=24, state_width=17, chain_depth=4, extra={"n_accounts": 8}),
        "w3s24": Knobs(steps_max=24, state_width=33, chain_depth=10, extra={"n_accounts": 16}),
    },
    "codetrace": {  # 子操作数 = 一条语句里依次执行几次赋值
        "w1s24": Knobs(steps_max=24, state_width=4, chain_depth=1, extra={"nvars": 4}),
        "w2s24": Knobs(steps_max=24, state_width=8, chain_depth=4, extra={"nvars": 8}),
        "w3s24": Knobs(steps_max=24, state_width=12, chain_depth=10, extra={"nvars": 12}),
    },
    "mines": {  # 连锁规模带 = 每步翻开多少格
        "w1s20": Knobs(steps_max=20, state_width=64, extra={"h": 8, "w": 8, "mine_density": 0.3, "fill_band": (1, 3)}),
        "w2s20": Knobs(steps_max=20, state_width=144, extra={"h": 12, "w": 12, "mine_density": 0.22, "fill_band": (8, 20)}),
        "w3s20": Knobs(steps_max=20, state_width=256, extra={"h": 16, "w": 16, "mine_density": 0.16, "fill_band": (20, 60)}),
    },
    "othello": {
        "w1s20": Knobs(steps_max=20, state_width=37, extra={"n": 6}),
        "w2s20": Knobs(steps_max=20, state_width=65, extra={"n": 8, "prefer_high_flips": True, "plies_per_step": 2}),
        "w3s20": Knobs(steps_max=20, state_width=101, extra={"n": 10, "prefer_high_flips": True, "plies_per_step": 4}),
    },
    "weiqi": {
        "w1s24": Knobs(steps_max=24, state_width=52, extra={"n": 7}),
        "w2s24": Knobs(steps_max=24, state_width=84, extra={"n": 9, "prefer_captures": True, "plies_per_step": 3}),
        "w3s24": Knobs(steps_max=24, state_width=172, extra={"n": 13, "prefer_captures": True, "plies_per_step": 6}),
    },
    "filesys": {  # prefer_recursive = 强制挑子孙最多的目录做递归操作
        "w1s24": Knobs(steps_max=24, state_width=13, extra={"prefer_recursive": 0.0}),
        "w2s24": Knobs(steps_max=24, state_width=25, extra={"prefer_recursive": 0.5, "max_nodes": 80, "output_budget": 131072}),
        "w3s24": Knobs(steps_max=24, state_width=45, extra={"prefer_recursive": 0.7, "max_nodes": 120, "output_budget": 131072}),
    },
    "s5perm": {  # 多块并行：宽度 = 5×blocks，每步触碰 ops_per_step 块
        "w1s24": Knobs(steps_max=24, state_width=5, extra={"blocks": 1, "ops_per_step": 1}),
        "w2s24": Knobs(steps_max=24, state_width=20, extra={"blocks": 4, "ops_per_step": 2}),
        "w3s24": Knobs(steps_max=24, state_width=40, extra={"blocks": 8, "ops_per_step": 5}),
    },
}

# ---------------------------------------------------------------------------
# 发布网格（2026-08-02）：难度 = **步数窗口 × 机制分支**，每步工作量固定在 w2 档。
#
# 步数不做成格：一条 run 就是一整条生存曲线（规范 §5.1），所有前缀的全对率都能从
# 「首次偏离步」读出来。所以发布轨迹统一放到 **48 步**，步数轴靠前缀读，不靠建四套题。
# 48 步的依据是预算：`2 x snap_tok x 48` 在每个域都装得下（最贵的 filesys 是 84,960，
# 声明 131,072）。见 doc/difficulty-grid-2026-08-02.md。
#
# 机制列只列**已实现**的（见 core/mechanisms.py 的表）：ledger 有 defer/undo/loop，
# life/mines/othello/weiqi 有 event，filesys/codetrace/s5perm 目前只有纯顺序列。
# ---------------------------------------------------------------------------
_EVENT = {"mech_pin": "event", "mech_params": {"event": {"rate": 0.3}}}

RELEASE48: dict[str, dict[str, Knobs]] = {
    "life": {
        "w2s48": Knobs(steps_max=48, state_width=144, change_rate_target=0.12,
                       extra={"h": 12, "w": 12, "density": 0.35}),
        "w2s48+event": Knobs(steps_max=48, state_width=144, change_rate_target=0.12,
                             extra={"h": 12, "w": 12, "density": 0.35, **_EVENT}),
    },
    "ledger": {
        "w2s48": Knobs(steps_max=48, state_width=17, chain_depth=4,
                       extra={"n_accounts": 8}),
        "w2s48+defer": Knobs(steps_max=48, state_width=17, chain_depth=4, extra={
            "n_accounts": 8, "mech_pin": "defer",
            "mech_params": {"defer": {"rate": 0.35, "max_delay": 4}}}),
        "w2s48+undo": Knobs(steps_max=48, state_width=17, chain_depth=4, extra={
            "n_accounts": 8, "mech_pin": "undo",
            "mech_params": {"undo": {"rate": 0.35, "max_undo_depth": 4}}}),
        "w2s48+loop": Knobs(steps_max=48, state_width=17, chain_depth=4, extra={
            "n_accounts": 8, "mech_pin": "loop",
            "mech_params": {"loop": {"rate": 0.35, "max_recent": 4}}}),
    },
    "filesys": {
        # 最贵的域。快照随递归树增长且**按 seed 波动很大**：12 个 seed 里最大需求 142,176
        # （2 x 1481 tok/步 x 48）。按最坏 seed 声明，而不是让闸门 d 去拒采样——
        # 拒采样会系统性丢掉大树的 seed，等于偷偷把这个域改简单了。
        "w2s48": Knobs(steps_max=48, state_width=25,
                       extra={"prefer_recursive": 0.5, "max_nodes": 80,
                              "output_budget": 262144}),
    },
    "codetrace": {
        "w2s48": Knobs(steps_max=48, state_width=8, chain_depth=4, extra={"nvars": 8}),
    },
    "mines": {
        "w2s48": Knobs(steps_max=48, state_width=256,
                       extra={"h": 16, "w": 16, "mine_density": 0.18, "fill_band": (2, 6)}),
        "w2s48+event": Knobs(steps_max=48, state_width=256,
                             extra={"h": 16, "w": 16, "mine_density": 0.18,
                                    "fill_band": (2, 6), **_EVENT}),
    },
    "othello": {
        "w2s48": Knobs(steps_max=48, state_width=101,
                       extra={"n": 10, "prefer_high_flips": True, "plies_per_step": 1}),
        "w2s48+event": Knobs(steps_max=48, state_width=101,
                             extra={"n": 10, "prefer_high_flips": True,
                                    "plies_per_step": 1, **_EVENT}),
    },
    "weiqi": {
        "w2s48": Knobs(steps_max=48, state_width=84,
                       extra={"n": 9, "prefer_captures": True, "plies_per_step": 1}),
        "w2s48+event": Knobs(steps_max=48, state_width=84,
                             extra={"n": 9, "prefer_captures": True,
                                    "plies_per_step": 1, **_EVENT}),
    },
    "s5perm": {
        "w2s48": Knobs(steps_max=48, state_width=5, extra={"blocks": 2}),
    },
}

# 长轨迹格（2026-08-02）：48 步对 GPT-5.x 太容易——首轮断裂扫描里 ledger/codetrace 上
# 三个 5.x 模型**全部 48 步不断**，图上是三条平线，量不出差别。
# 既然步数是主轴、且这两个域每步只有 24–88 tok，正确的加难方式是**把轨迹拉长**而不是升
# 难度档：升档会换成另一批题，拉长仍是同一条轨迹的更远前缀，跨模型可比。
# 预算：codetrace 2x24x200 = 9,600；ledger 2x88x200 = 35,200。
LONG: dict[str, dict[str, Knobs]] = {
    "codetrace": {
        "w2s200": Knobs(steps_max=200, state_width=8, chain_depth=4, extra={"nvars": 8}),
    },
    "ledger": {
        "w2s200": Knobs(steps_max=200, state_width=17, chain_depth=4,
                        extra={"n_accounts": 8, "output_budget": 65536}),
    },
    "s5perm": {
        "w2s200": Knobs(steps_max=200, state_width=5, extra={"blocks": 2}),
    },
}

# Frontier 档 × 48 步（2026-08-02）。
#
# 200 步实测证明：`w2` 上 GPT-5.x 的单步准确率 > 0.997，加步数是指数级低效的加难方式
# （见 doc/difficulty-grid-2026-08-02.md 的修正节）。要让 frontier 落进有刻度的区间，
# 必须提每步工作量——这三个档位来自并行 session 的 frontier 校准（hist score 落在 10–30 带）：
# `ledger/w4+3机制` 24.3、`weiqi/w4` 13.9、`life/w4` 16.0。这里把它们移到统一的 48 步窗口，
# 让断裂曲线与 w2 档共用同一条横轴。
FRONTIER48: dict[str, dict[str, Knobs]] = {
    "ledger": {
        "w4s48+defer,undo,loop": Knobs(steps_max=48, state_width=49, chain_depth=20, extra={
            "n_accounts": 24,
            "mech_set": ["defer", "undo", "loop"],
            "mech_params": {
                "defer": {"rate": 0.32, "max_delay": 6},
                "undo": {"rate": 0.28, "max_undo_depth": 6},
                "loop": {"rate": 0.28, "max_recent": 6},
            },
            # 24 步版实测最坏 seed 需 69,120；48 步按比例翻倍再留余量
            "output_budget": 262144,
        }),
    },
    "life": {
        "w4s48": Knobs(steps_max=48, state_width=400, change_rate_target=0.12,
                       extra={"h": 20, "w": 20, "density": 0.38, "output_budget": 131072}),
    },
    "weiqi": {
        "w4s48": Knobs(steps_max=48, state_width=292,
                       extra={"n": 17, "prefer_captures": True, "plies_per_step": 10,
                              "output_budget": 262144}),
    },
}

# 48 步窗口下的完整档位阶梯（2026-08-02）。
#
# 用途是**标定**，不是扫描：`scripts/calibrate_tier.py` 用 oneshot 臂在这些候选档上测
# 单步 p̂，选出让目标模型落进有信息区间的那一档，然后只在那一档上做正式测量。
# 首轮实测 33 个「模型 × 格」组合里 76% 是平线（39% 地板 + 36% 天花板），
# 就是因为每域只有一个固定档、而不同能力的模型需要不同档。
TIERS48: dict[str, dict[str, Knobs]] = {
    "life": {
        "w1s48": Knobs(steps_max=48, state_width=64, change_rate_target=0.14,
                       extra={"h": 8, "w": 8, "density": 0.35}),
        "w3s48": Knobs(steps_max=48, state_width=256, change_rate_target=0.12,
                       extra={"h": 16, "w": 16, "density": 0.38, "output_budget": 65536}),
    },
    "ledger": {
        "w1s48": Knobs(steps_max=48, state_width=9, chain_depth=1, extra={"n_accounts": 4}),
        "w3s48": Knobs(steps_max=48, state_width=33, chain_depth=10,
                       extra={"n_accounts": 16, "output_budget": 65536}),
    },
}

# 机制强度旋钮（2026-08-03）。
#
# `_EVENT` 的 rate=0.3 太猛：实测把 gpt-5.6/5.5/5.4 从 24/35/7 步**一致地砸到第 2 步**
# （降幅 3.5×–17×）。全砸到地板等于没有刻度——机制轴要能量出「多强的机制造成多大伤害」，
# 就必须有自己的强度旋钮，而不是只有开/关两档。
# r10 = 每 10 步约 1 次外生事件；r03 = 约每 33 步 1 次。
EVENT_RATES: dict[str, dict[str, Knobs]] = {
    "life": {
        "w2s48+event@r10": Knobs(steps_max=48, state_width=144, change_rate_target=0.12,
                                 extra={"h": 12, "w": 12, "density": 0.35,
                                        "mech_pin": "event",
                                        "mech_params": {"event": {"rate": 0.10}}}),
        "w2s48+event@r03": Knobs(steps_max=48, state_width=144, change_rate_target=0.12,
                                 extra={"h": 12, "w": 12, "density": 0.35,
                                        "mech_pin": "event",
                                        "mech_params": {"event": {"rate": 0.03}}}),
    },
}

# 长窗口 × 会断裂的档位（2026-08-03）：量 self-conditioning 的**幅度**。
#
# ⚠️ 下面这段推理里的「m=1.14 [1.07,1.27]」已于 2026-08-03 撤回（它是在深度不平坦的格上
# 估的，见 scripts/hazard.py 的 depth_flatness）。但选格的**约束本身**仍然成立，且这两个格
# 已经按它跑完了 v5，所以原文保留。v5 的结果与下一步见 POWERED150。
#
# n=20 定稿测到 hazard 递增（m=1.14 [1.07,1.27]，第 48 步是第 1 步的 1.72 倍），但 48 步只
# 覆盖了效应的开头。要量幅度必须同时满足两件事，而它们互相拉扯：
#   · 窗口够长（深处才有 hazard 可看）
#   · 单步 p 够高，使相当比例的 run 活到深处 —— 否则深处没有事件
# 反推：p=0.955（life/w2 对 gpt-5.6）时 S(100)=0.01，深处是空的；p=0.979（ledger/w3 的标定值）
# 时 S(100)=0.12，88% 在 100 步内断裂、事件铺满 1–100，这才是能估形状的分布。
# 已有的 200 步格反过来错在另一端：p>0.997，零失败事件。
LONG_BREAKING: dict[str, dict[str, Knobs]] = {
    "ledger": {
        # 标定值 p=0.979（gpt-5.6-sol）⇒ B50≈33，事件铺满 1–100
        "w3s150": Knobs(steps_max=150, state_width=33, chain_depth=10,
                        extra={"n_accounts": 16, "output_budget": 65536}),
    },
    "life": {
        # 用来补深处的事件。**必须用大盘面**：8x8 在 150 步内 20/20 个 seed 全部进入周期
        # （最早第 40 步），闸门 e 全拒；16x16 过 4/10、20x20 过 6/10。
        # 格数越多越晚稳定，这是 life 在长窗口下的硬约束。
        "w4s150": Knobs(steps_max=150, state_width=400, change_rate_target=0.10,
                        extra={"h": 20, "w": 20, "density": 0.38,
                               "output_budget": 65536}),
    },
}

# 复述假说的对照（2026-08-06）：机制字段**在**，但机制动作**从不发生**（rate=0）。
#
# 实测（90 条/格，跑满）：`+loop` 让任务容易 9.6 倍（q 0.0153→0.0016，73% 跑满 200 步），
# `+undo` 容易 2.5 倍，而 `+defer` 难 1.42 倍。更奇的是 `+loop` 的 **hazard 递减**
# （m=0.65 [0.50,0.85]，区间排除 1）——模型越走越准，全项目仅此一例。
#
# 假说：`recent`/`log` 是**过去的记录**，模型每步被迫把刚发生的事重写一遍，等于强制复述；
# 而 `defer` 的 `pending` 是**未来的义务**。要验证就得把「维护记录」与「重放本身容易」分开：
# 这两个格让 `recent`/`log` 照常维护并汇报，但 `repeat`/`undo` 动作永不发生。
REHEARSAL_CONTROL: dict[str, dict[str, Knobs]] = {
    "codetrace": {
        "w2b8s200+loop@rate0": Knobs(steps_max=200, state_width=8, chain_depth=8, extra={
            "nvars": 8, "mech_pin": "loop",
            "mech_params": {"loop": {"rate": 0.0, "max_recent": 3}},
            "output_budget": 262144}),
        "w2b8s200+undo@rate0": Knobs(steps_max=200, state_width=8, chain_depth=8, extra={
            "nvars": 8, "mech_pin": "undo",
            "mech_params": {"undo": {"rate": 0.0, "max_undo_depth": 3}},
            "output_budget": 262144}),
    },
}

# 八域长程网格的其余候选（2026-08-06 修订）：先前把这四个域判成不可行是错的，
# 其中 life/filesys 是我配错参数。详见 doc/long-horizon-grid-plan-2026-08-06.md 的修订节。
LONG150_REST: dict[str, dict[str, Knobs]] = {
    "life": {
        # 14x14 / 16x16 密度 0.38：能撑 150 步（闸门通过率仅 3–4/10，其余进周期/静止），
        # w≈30 ⇒ gpt-5.5 预测 q≈0.019 在带内。**别设 change_rate_target** ——
        # 设错了闸门 f 会拒（我把 0.07 的实测配成 0.03，白判了一轮「结构性卡死」）。
        "w2s150@14x14": Knobs(steps_max=150, state_width=196,
                              extra={"h": 14, "w": 14, "density": 0.38, "output_budget": 131072}),
        "w2s150@16x16": Knobs(steps_max=150, state_width=256,
                              extra={"h": 16, "w": 16, "density": 0.38, "output_budget": 131072}),
    },
    # life 回到短程层（2026-08-06 实测）：150 步下 q=0.044（14x14）/ 0.105（16x16），
    # B50 只有 16 和 7 步 —— 150 步窗口量到的是同一个短程数字，白花 143 步预算。
    # 两头卡死：要落进带内需 w≈10，而 w 几乎不随盘面缩小（面积减 27% 只换来 w 减 17%，
    # 约 w ∝ 面积^0.6，外推到 w=10 要 6x6），而 12x12 以下闸门就开始拒（进周期/静止）。
    #
    # ⚠️ 48 步窗口**更不平坦**（1.89–2.30x，比 150 步的 1.68x 还差）：盘面演化是衰减的，
    # 48 步全落在最陡那一段，150 步的后半段反而把比值摊平了。所以短窗口也救不了形状，
    # life 只报断裂点。
    "life48": {
        "w2s48@14x14d38": Knobs(steps_max=48, state_width=196,
                                extra={"h": 14, "w": 14, "density": 0.38, "output_budget": 131072}),
        "w2s48@12x12d30": Knobs(steps_max=48, state_width=144,
                                extra={"h": 12, "w": 12, "density": 0.30, "output_budget": 131072}),
    },
    # 容量有界的域没有工作量难度轴（每步工作量被动力学钉在地板上，见 doc/conclusions §V.1）。
    # 唯一还能动的是**机制轴**：`event` 让环境在预定步自己改状态。
    # 48 步上实测过它让 w 只涨 1.06–1.40× 而 eps 涨 1.85–9.56×（跨任务不变量 §1）——
    # 也就是说它走的是 λ 轴、不被工作量吸收，正好补上缺的那条轴。
    #
    # ⚠️ 但按结论 J，机制**不是单向的难度轴**（`undo`/`loop` 反而让任务容易 2.5–9.6×），
    # 所以这三个格必须逐个实测，不能假定它们更难。
    # ⚠️ `filesys` 没有实现 event，补不了。
    "event_tier": {
        "mines/w2s150@20x20+event": Knobs(steps_max=150, state_width=400, extra={
            "h": 20, "w": 20, "mine_density": 0.16, "fill_band": (1, 3),
            "mech_pin": "event", "mech_params": {"event": {"rate": 0.3}},
            "output_budget": 131072}),
        "weiqi/w2s200@n17+event": Knobs(steps_max=200, state_width=292, extra={
            "n": 17, "plies_per_step": 1,
            "mech_pin": "event", "mech_params": {"event": {"rate": 0.3}},
            "output_budget": 262144}),
        "othello/w2s150@16x16+event": Knobs(steps_max=150, state_width=257, extra={
            "n": 16, "plies_per_step": 1,
            "mech_pin": "event", "mech_params": {"event": {"rate": 0.3}},
            "output_budget": 262144}),
    },
    "othello": {
        # 16x16 每步一子：150 步没问题，但平坦度 1.44x（16/18/20x20 都是 1.44–1.49x，
        # 与盘面无关，是翻子动力学本身）⇒ **只报断裂点，不报形状**。
        "w2s150@16x16": Knobs(steps_max=150, state_width=257,
                              extra={"n": 16, "plies_per_step": 1, "output_budget": 262144}),
    },
    "filesys": {
        # 窗口被输出预算钉在 ~120 步：需求 = 步数 × 每步快照 × 2，而快照是整棵树。
        # 150 步需 64.7 万（超端点），120 步只需 37.9 万，全过闸门。平坦度 1.41x ⇒ 只报断裂点。
        "w2s120@n30": Knobs(steps_max=120, state_width=30, chain_depth=1,
                            extra={"max_nodes": 30, "output_budget": 524288}),
    },
}

# A 层长程网格的候选（2026-08-06）——「发布网格拉到 150 步」的标定对象。
#
# 背景见 doc/long-horizon-grid-plan-2026-08-06.md。要点：**只有一半的域能拉长**。
# 动作消耗有限资源的域受一条守恒关系约束，实测于 mines：
#
#     步数 × 每步工作量 ≈ 盘面容量
#     251 × 1.0 = 251 | 62 × 6.0 = 372 | 90 × 6.0 = 540   （容量 400 / 400 / 576）
#
# othello/weiqi 是同一约束的另一种形式：每步落一子 ⇒ 最长步数 ≈ 格数 / plies_per_step，
# 所以用多手提高 w 会**直接除掉**地平线。实测 weiqi 17x17 把 plies 从 1 提到 4，
# w 2.4→6.4，而深度平坦度 1.08x→**2.29x**（盘面填满让后期步本来就更难）。
#
# 因此下面这些配置一律取「每步一子 / 稀连锁」——牺牲 w 换步数，靠窗口长度而不是单步难度
# 去积累失败事件。四个候选都过了 16/16 闸门，平坦度 1.01–1.12x。
LONG150_CANDIDATES: dict[str, dict[str, Knobs]] = {
    "weiqi": {
        # 17x17 每步一子：能到 260 步，w=2.1，平坦度 1.12x。按 weiqi 实测 eps≈0.005 预测 q≈0.011
        "w2s150@n17": Knobs(steps_max=150, state_width=289,
                            extra={"n": 17, "plies_per_step": 1, "output_budget": 65536}),
        # 标定结果：150 步下 q≈0.004，B50≈154 **落在窗口外**（预测 0.011 高估了 2.7 倍）。
        #
        # 加难行不通：1→2 手/步只把 w 从 2.1 抬到 2.7，平坦度却从 1.12x 崩到 1.67x。
        # 容量有界的域每步工作量由动力学定、不由旋钮定，所以这类域的标定旋钮是**窗口**：
        # q 定死了就让步数去够 B50。200 步实测 10/10 过闸门、w=2.2、平坦度 1.20x
        # （240 步是 1.27x，超 1.25 上限；容量上限约 260 步）。
        "w2s200@n17": Knobs(steps_max=200, state_width=292,
                            extra={"n": 17, "plies_per_step": 1, "output_budget": 262144}),
    },
    "mines": {
        # 20x20 稀连锁：w=1.0（守恒关系下 150 步最多只能到 w≈2.7），可能偏易，探针会说话
        "w2s150@20x20": Knobs(steps_max=150, state_width=400,
                              extra={"h": 20, "w": 20, "mine_density": 0.16,
                                     "fill_band": (1, 3), "output_budget": 65536}),
        # ⚠️ 试过 24x24 中连锁（容量 576，朴素算 150 步允许 w≈3.8）——**生成失败，盘面仍不够**。
        # 守恒关系比朴素计数更紧：连锁大小是随机的，格子消耗不均匀，所以实际可用的 w
        # 明显低于 `容量/步数`。mines 在 150 步窗口下只能是稀连锁那一档。
    },
    "s5perm": {
        # ⚠️ 这两档的 `changed_fields` **都是 32**，分不开；分得开的是 `ops_total`（128 vs 256）。
        # 所以预测 q 必须用 ops，不能用 changed —— 正是 predict_q 文档里记的那个坑。
        "w8s150@cascade": Knobs(steps_max=150, state_width=40, chain_depth=128,
                                extra={"blocks": 8, "action_mode": "cascade",
                                       "cascade_rounds": 8, "output_budget": 65536}),
        # 难度梯子的低档（2026-08-10）：codetrace 上实测响应**饱和**（局部指数 1.80→0.46），
        # 而 s5perm 只有 rounds 8/16 两档、比值 2。加 rounds=4 凑成几何比 2 的三档
        # （chain_depth 64/128/256），检验饱和是不是跨域的性质还是 codetrace 特有的。
        "w7s150@cascade": Knobs(steps_max=150, state_width=40, chain_depth=64,
                                extra={"blocks": 8, "action_mode": "cascade",
                                       "cascade_rounds": 4, "output_budget": 65536}),
        # 分开 s5perm 上两个绑在一起的量（2026-08-13）。`gpt-5.6-sol` 在这个域比 5.5 差 6.0×，
        # 而两个解释已被排除：状态槽位的命名（`s5_code` 外衣，结论 XVII）与非阿贝尔复合
        # （Z₅ 可解对照，结论 XVIII）。剩下两个候选在默认配置里是耦合的：
        #   每步改动 32 个字段（全场最多）—— 由 `blocks` 决定（每步重写整个置换）
        #   每步 8 轮级联复合          —— 由 `cascade_rounds` 决定
        # 这两个格各只动一个：
        "w8s150@cascade,blocks2": Knobs(steps_max=150, state_width=10, chain_depth=128,
                                       extra={"blocks": 2, "action_mode": "cascade",
                                              "cascade_rounds": 8, "output_budget": 65536}),
        "w8s150@cascade,rounds1": Knobs(steps_max=150, state_width=40, chain_depth=16,
                                       extra={"blocks": 8, "action_mode": "cascade",
                                              "cascade_rounds": 1, "output_budget": 65536}),
        # 轮数梯子补点（2026-11-02 主实验）：固定 8 组，每步级联轮数 1/2/4/8，
        # 只改每步的内部计算量、不改状态大小。4 轮就是上面的 `w7s150@cascade`（参数完全相同，
        # 再起一个名字会被 cell_of 反查回那个名字），这里只补 2 轮。chain_depth 按 16×轮数。
        "w8s150@cascade,rounds2": Knobs(steps_max=150, state_width=40, chain_depth=32,
                                       extra={"blocks": 8, "action_mode": "cascade",
                                              "cascade_rounds": 2, "output_budget": 65536}),
        "w9s150@cascade": Knobs(steps_max=150, state_width=40, chain_depth=256,
                                extra={"blocks": 8, "action_mode": "cascade",
                                       "cascade_rounds": 16, "output_budget": 65536}),
    },
}

# 功效格（2026-08-04）：把 hazard 形状的区间收窄到能下结论的宽度。
#
# v5 在 `ledger/w3s150` 上跑了 60 条 run（三个 5.x 模型各 20 条），只拿到 **16 次首错
# 事件 / 7,779 个观测步**，q = 0.0021 [0.0013, 0.0033]。合并形状 m = 1.11，95%CI
# [0.67, 1.67] —— 这个区间同时容得下「强 self-conditioning」和「hazard 递减」，
# 所以它什么都没回答。而这次的格是**深度平坦的**（1.05x），失败不在混淆而在样本。
#
# 半宽随事件数怎么缩（用本仓的 profile-likelihood 估计量在模拟数据上实测）：
#
#     33 个事件  ±0.36        143 个  ±0.16        516 个  ±0.06
#
# 即 ±0.15 需要约 **180 个事件**。关键在于：一条 run 只贡献**一个**首错事件（首偏之后
# 状态已经错了，后面的步不是独立观测），所以事件数 = 断裂的 run 数，功效来自
# **格够难**而不是窗口够长：
#
#     q=0.002（w3s150）    要 ~550 条 run × 150 步 ≈ 82,000 次调用
#     q=0.03（+机制）      要 ~190 条 run，平均 30 步就断 ≈ 6,000 次调用
#
# 加机制是提 q 最快的旋钮（v1 实测 `+defer` 把 gpt-5.5 的 B90 从 >48 压到 3）。
# 两个候选都在 **150 步下**实测了深度平坦度（1.10x / 1.11x）—— 这一步不能省：
# defer 的在飞队列会随轨迹累积，48 步的平坦度不保证 150 步仍然平坦。
#
# 先用小样本按 q 选一档：太难（首错全挤在前 5 步）就没有深度可看，太易就回到 v5 的困境。
# 已实测的 q 阶梯（`hist` 臂，逐模型）——候选就是照这张表在缺口里插的：
#
#     格                       gpt-5.4   gpt-5.5   gpt-5.6-sol
#     w2s48                     0.0000    0.0000    0.0000
#     w2s48+defer               0.0044    0.0051    0.0000
#     w3s150                    0.0034    0.0028    0.0003
#     w4s48+defer,undo,loop     0.5556    0.8333    0.0667
#
# 最后两行之间是 **160 倍的空档**，而目标 q≈0.017（150 步窗口下中位首错落在第 40 步左右，
# 92% 的 run 会断，约 195 条 run 换到 180 个事件）。所以两端都不能用：
# `w4s48+defer,undo,loop` 对 5.4/5.5 是地板（首错步 0,0,0,0,0,0,1,1,3,3），
# `w3s150` 与 `+defer` 又差一个数量级。
#
# 还有一件事决定了这里要**逐模型选格**：5.6 在 ledger 上比 5.4/5.5 可靠约 10 倍，
# 一个格不可能同时把三个模型放进 q≈0.017。合并检验本来就是「共享 m、每组各自 λ」，
# 所以每个模型用自己那一档是合法的——λ 不同不影响形状是不是同一个。
POWERED150: dict[str, dict[str, Knobs]] = {
    "ledger": {
        # 候选 A：在标定过的 w3 上只加 defer。预测 q≈0.008（5.4/5.5）——可能仍偏易。
        "w3s150+defer": Knobs(steps_max=150, state_width=33, chain_depth=10, extra={
            "n_accounts": 16,
            "mech_set": ["defer"],
            "mech_params": {"defer": {"rate": 0.32, "max_delay": 6}},
            # 实测 signature 通道 58,050 tok/150 步，闸门 d 的 2x 余量要 116,100
            "output_budget": 131072,
        }),
        # 候选 B 的无机制对照（2026-11-02 主实验）：同样 24 个账户、每条转账最多 20 段、150 步，
        # 不加 defer。与 `w4s150+defer` 比较，看同一基础规模下加入延迟结算让表现下降多少。
        # output_budget 先取 defer 档的一半，实测见生成闸门。
        "w4s150": Knobs(steps_max=150, state_width=49, chain_depth=20, extra={
            "n_accounts": 24,
            "output_budget": 131072,
        }),
        # 候选 B：w4 档 + 只加 defer。工作量翻倍（w 7.4 -> 14.7），预测 q≈0.016，
        # 正对着目标——这是当前最像的一档。
        "w4s150+defer": Knobs(steps_max=150, state_width=49, chain_depth=20, extra={
            "n_accounts": 24,
            "mech_set": ["defer"],
            "mech_params": {"defer": {"rate": 0.32, "max_delay": 6}},
            # 实测 99,750 tok/150 步 -> 2x = 199,500
            "output_budget": 262144,
        }),
        # 候选 C：再加 undo，给 5.6 用（它比另两个可靠 10 倍，B 档对它大概仍是天花板）。
        #
        # ⚠️ 这里原先写的是「刻意不含 `loop`：`w2s48+loop` 的平坦度 1.30x 超过 FLAT_LIMIT」。
        # **那个理由是错的**：1.30x 是 `depth_flatness` 默认 3 个实例的读数，而它随实例数收敛
        # ——3:1.30 / 6:1.20 / 8:1.13 / 16:1.10 / 24:1.06。`ledger/w2s48+loop` 实际是**平的**。
        # 排除 loop 因此没有依据（不过这一档本来也不需要它，保留现状）。
        # 这是同一个小样本问题的第三次现形，默认值已提到 16（FLATNESS_INSTANCES）。
        "w4s150+defer,undo": Knobs(steps_max=150, state_width=49, chain_depth=20, extra={
            "n_accounts": 24,
            "mech_set": ["defer", "undo"],
            "mech_params": {
                "defer": {"rate": 0.32, "max_delay": 6},
                "undo": {"rate": 0.28, "max_undo_depth": 6},
            },
            # 实测 143,550 tok/150 步 -> 2x = 287,100
            "output_budget": 524288,
        }),
        # 候选 D（上界对照）：frontier 档 + 三个机制拉到 150 步。48 步版对 5.4/5.5 已是地板，
        # 留着只为把阶梯的上端钉住。
        "w4s150+defer,undo,loop": Knobs(steps_max=150, state_width=49, chain_depth=20, extra={
            "n_accounts": 24,
            "mech_set": ["defer", "undo", "loop"],
            "mech_params": {
                "defer": {"rate": 0.32, "max_delay": 6},
                "undo": {"rate": 0.28, "max_undo_depth": 6},
                "loop": {"rate": 0.28, "max_recent": 6},
            },
            "output_budget": 524288,
        }),
    },
}

# 第二个功效格（2026-08-05）：把「hazard 形状因模型而异」推到第二个域。
#
# v7 在 `ledger/w4s150+defer` 上测到 gpt-5.4 的 m=1.83 [1.58,2.15] 而 gpt-5.5 是
# 1.10 [0.93,1.30]（同质性 p<0.0001）。这条要成为**模型属性**而不是「模型 × 那个格」的
# 属性，必须在第二个深度平坦的格上复现。
#
# 为什么是 codetrace：它的 `w2s48` 深度平坦度 1.06x、`w2s200` 1.02x，是全仓最平的域
# （每步只改几个变量，状态不随轨迹增长）。
#
# 定档的两个约束互相拉扯：
#   · q 要够高（目标 ~0.02）——codetrace 对 5.x 是天花板，`w2s200` 实测 q≈0.0009
#   · defer 的在飞队列不能随深度累积——否则又是「任务变难」而不是「模型退化」
# 实测（8 实例、200 步、按四分位）：`rate=0.35, max_delay=4` 的队列长度 0.63→0.85
# （1.39x，不合格）；降到 `rate=0.20, max_delay=3` 是 0.33→0.37（1.13x）、渲染 1.04x。
#
# 所以只能靠**加大每步工作量**提 q，而 codetrace 的宽度被 `VARS`（8 个变量）钉住了
# ——`nvars>8` 会被静默截断（见 tests 里 test_codetrace_declared_width_matches_realized）。
# 上限是 w≈7，按 codetrace 的 eps(gpt-5.5)=0.00138 反推 q≈0.0096：200 步窗口下
# 87% 的 run 会断裂，200 条 run 换到约 174 个事件，够用（v7 用 191 个事件拿到 ±0.2 的区间）。
# 弱模型侧的功效格（2026-08-05）：把「形状因模型而异」的检验扩到 GPT 之外。
#
# `gpt-5.4` 与 `gpt-5.5` 的形状差异是在 q≈0.02 的格上测到的，而 GLM-5.2 在**最容易**的
# ledger 档上实测 q=0.1125（`w1step24`）—— 比那个régime 难 10 倍，它根本走不到深处。
# 所以要测它的形状，就得在**它自己的尺度**上测：q≈0.11 ⇒ 中位首错第 6 步，48 步窗口内
# 99.7% 会断裂，100 条 run 换到约 100 个事件、铺在 1–40 步。
#
# 跨模型比形状是合法的：合并检验本来就是「共享 m、每组各自 λ」，λ 不同不影响形状是否同一个。
# 深度平坦度实测 changed 1.02x、渲染 1.05x（16 实例）——w1 档每步只改 1.7 个字段，
# 是全仓最平的格之一。
WEAK48: dict[str, dict[str, Knobs]] = {
    "ledger": {
        "w1s48": Knobs(steps_max=48, state_width=9, chain_depth=1,
                       extra={"n_accounts": 4, "output_budget": 65536}),
    },
}

POWERED200: dict[str, dict[str, Knobs]] = {
    "codetrace": {
        # ⚠️ q 未定。46/60 完成时读出 0.21（gpt-5.4）/ 0.26（gpt-5.5），**但那是有偏读数**：
        # 早停开关让早断的 run 先完成，未跑完的批次会把 q 系统性高估
        # （见 scripts/calibrate_tier.py 的 rate_bounds）。计入被杀掉的 14 条后
        # 真值区间只能说是 **q ∈ [0.016, 0.257]**（下界=未完成的全部跑满，上界=朴素读数；
        # 分片串行时上界只能取朴素值，见 rate_bounds 的文档）。要定档必须跑满整批。
        # 唯一可靠的部分：断裂的那些 run 首错在第 1–11 步，所以这一档确实偏难。
        "w5s200+defer": Knobs(steps_max=200, state_width=8, chain_depth=32, extra={
            "nvars": 8,
            "mech_pin": "defer",
            "mech_params": {"defer": {"rate": 0.20, "max_delay": 3}},
            "output_budget": 262144,
        }),
        # 按实测幂律重新定档（2026-08-05）——**这条拟合已作废**：它用的 q=0.257 是上面那个
        # 有偏读数，所以 `q ∝ depth^2.72` 与「depth≈12 对应 q≈0.02」都不成立。
        # depth=12 后来跑满了：gpt-5.5 的 72/72 给出 q = 0.250，确实太难。
        # ✅ 选定这一档：16 个实例下三个代理量全平（changed 1.02x、渲染 1.09x、队列 1.19x），
        # 预测 q≈0.018。⚠️ 6 个实例时队列读作 1.72x、会被误判为不合格——平坦度筛查自己
        # 也需要样本量（见 scripts/hazard.py 的 FLATNESS_INSTANCES）。
        "w3s200+defer": Knobs(steps_max=200, state_width=8, chain_depth=12, extra={
            "nvars": 8, "mech_pin": "defer",
            "mech_params": {"defer": {"rate": 0.20, "max_delay": 3}},
            "output_budget": 262144,
        }),
        # ✗ 渲染大小随深度涨 1.29x（153 -> 198，延迟语句的文本在累积），形状不可解释。
        # 留作阶梯的中间点，不用于形状估计。
        "w4s200+defer": Knobs(steps_max=200, state_width=8, chain_depth=20, extra={
            "nvars": 8, "mech_pin": "defer",
            "mech_params": {"defer": {"rate": 0.20, "max_delay": 3}},
            "output_budget": 262144,
        }),
        # 纯串行的三档（2026-08-05 第二轮）：**去掉 defer**。
        #
        # 为什么去掉：`w3s200+defer`（depth 12）在 gpt-5.5 上 72/72 跑满、q = 0.250——
        # 这是无偏读数，该档确实太难；而 depth 32 也是 ~0.25，说明已经饱和。
        # 已有的另一端是 `w2s200`（depth 4、无机制）q = 0.0028（gpt-5.5）。中间差 90 倍，
        # 但**分不清是 depth 还是 defer 干的**——`w2s48+defer` 从未跑过模型，没有隔离点。
        #
        # 形状复现并不需要机制：去掉 defer 就没有在飞队列，平坦度问题从源头消失
        # （`w2s200` 实测 1.02x）。所以这三档只动 chain_depth，从 q=0.0028 那端往上找 0.02。
        "w2b6s200": Knobs(steps_max=200, state_width=8, chain_depth=6,
                          extra={"nvars": 8, "output_budget": 262144}),
        # 机制的代价是**乘性**还是**改形状**？（2026-08-05）
        #
        # 先前只在 `life/w2s48+event` 上量到机制效应，而那里的基线与加机制版的档位不同，
        # 分不清「机制」与「档位」。这三个格与 `w2b8s200` **只差一个机制**：同 chain_depth=8、
        # 同 200 步、同 nvars，所以差异可以归给机制本身。
        #
        # 要问的是比「代价多大」更锐的问题：**机制改的是 λ 还是 m？**
        #   · 若机制只是把 hazard 整体乘一个常数 ⇒ λ 变、**m 不变**（同质性检验不拒绝）
        #   · 若机制让失败随深度加速 ⇒ m 也变（同质性检验拒绝）
        # 这两种形态对「加机制等不等于换一个更难的档」的答案完全不同。
        #
        # 基线 q（gpt-5.5，跑满 96 条）= 0.0153。机制按 §2 实测让 eps 涨 1.9–9.6x，
        # 所以这三档预计 q ≈ 0.03–0.15，中位首错落在第 5–23 步——窗口 200 步足够。
        "w2b8s200+undo": Knobs(steps_max=200, state_width=8, chain_depth=8, extra={
            "nvars": 8, "mech_pin": "undo",
            "mech_params": {"undo": {"rate": 0.30, "max_undo_depth": 3}},
            "output_budget": 262144,
        }),
        "w2b8s200+loop": Knobs(steps_max=200, state_width=8, chain_depth=8, extra={
            "nvars": 8, "mech_pin": "loop",
            "mech_params": {"loop": {"rate": 0.30, "max_recent": 3}},
            "output_budget": 262144,
        }),
        # 「记录只有被读时才有用」的更弱版本（2026-08-07）：模型也许两个格都把 `recent`
        # 写得准（实测确实如此，rate0 的记录节错误 0%），却只在 `+loop` 里**去读**它。
        # 状态准确率量不到「有没有在读」，所以换个旋钮：把记录的**大小**变了，看
        # **普通步**的安全度跟不跟着走。repeat 率固定 0.30，只动 max_recent。
        #
        #   scratchpad 假说 ⇒ 记录越大，普通步越安全
        #   好处只来自 repeat 步本身 ⇒ 普通步与 max_recent 无关
        #
        # ⚠️ 更大的 `recent` 同时意味着更大的状态、更多要跟踪的东西，这**不利于** scratchpad
        # 假说。所以若普通步反而随记录变大而更安全，证据是硬的（混淆在反方向）。
        # 难度梯子的顶端（2026-08-10）：实测 ops 8 → 10 的 q 区间**重叠**（0.0153 对 0.0197），
        # 分不清是真饱和还是功效不足。ops 16 把间距拉到 2×，按 q∝ops^2.1 预测 q≈0.068 ——
        # 与 ops 8 差 4.4×，那个差距在 36 条上一定分得开。分不开就是真饱和。
        "w2b16s200": Knobs(steps_max=200, state_width=8, chain_depth=16, extra={
            "nvars": 8, "output_budget": 262144}),
        # 前沿档（2026-08-13）：顶部三名（sol/pro/5.1）在 w2b8s200 上区间大幅重叠 ——
        # 36 条只出 2–7 个事件（结论 XIX）。而 ops 单独已饱和（4→16 只买 6.1×）。
        #
        # 饱和的结构原因刚被找到：`VARS` 只有 a–h 八个，`nvars` 超过 8 静默截断，
        # 所以 ops 超过 8 之后必然覆盖已改过的变量。把 VARS 扩到 16 之后，
        # **两个旋钮变成超加性的**：ops16 单独 1.28×、nvars16 单独 1.26×，
        # 叠加实测 1.95×（改动 5.69 → 11.08），ops24+nvars16 到 2.32×（13.23）。
        # 平坦度全部 1.01×，仍可测形状。
        #
        # 顺带这是对结论 X 的一次证伪机会：若饱和真是「覆盖」造成的，
        # nvars=16 下的 ops 阶梯**不该**饱和。
        "w4b16s200@nv16": Knobs(steps_max=200, state_width=16, chain_depth=16, extra={
            "nvars": 16, "wide_vars": True, "output_budget": 262144}),
        "w4b24s200@nv16": Knobs(steps_max=200, state_width=16, chain_depth=24, extra={
            "nvars": 16, "wide_vars": True, "output_budget": 262144}),
        "w2b8s200+loop@r1": Knobs(steps_max=200, state_width=8, chain_depth=8, extra={
            "nvars": 8, "mech_pin": "loop",
            "mech_params": {"loop": {"rate": 0.30, "max_recent": 1}},
            "output_budget": 262144,
        }),
        "w2b8s200+loop@r8": Knobs(steps_max=200, state_width=8, chain_depth=8, extra={
            "nvars": 8, "mech_pin": "loop",
            "mech_params": {"loop": {"rate": 0.30, "max_recent": 8}},
            "output_budget": 262144,
        }),
        "w2b8s200+defer": Knobs(steps_max=200, state_width=8, chain_depth=8, extra={
            "nvars": 8, "mech_pin": "defer",
            "mech_params": {"defer": {"rate": 0.20, "max_delay": 3}},
            "output_budget": 262144,
        }),
        # ✅ 第二个功效格选定这一档：12 个探针实例的首错铺在 9–113 步，正是 200 步窗口要的分布
        # （目标 q≈0.007–0.01 ⇒ 中位首错 70–100 步）。平坦度 1.02x。
        "w2b8s200": Knobs(steps_max=200, state_width=8, chain_depth=8,
                          extra={"nvars": 8, "output_budget": 262144}),
        "w2b10s200": Knobs(steps_max=200, state_width=8, chain_depth=10,
                           extra={"nvars": 8, "output_budget": 262144}),
    },
}

# 为什么我按 `eps ∝ w` 预测这几档时错了（2026-08-05）——**不是定律的问题，是我用错了**。
#
# 我先前在这里写过「定律的适用范围是并行工作，`serial_depth` 这条轴不能外推」。
# **那条已撤回**：`weiqi` 的 w2->w4 把 serial_depth 从 1 提到 10，而定律在那上面照样成立
# （见 doc/cross-task-invariants-2026-08-04.md §1）。串行不是分界线。
#
# 真正的两个平凡错误：
#
# 1. **用 `changed_fields` 当 w，而它在 codetrace 上漏数了一半操作。** 定律比较的是两个格的
#    eps，所以只要 `changed/ops` 这个比例在两格**相同**它就会约掉：
#
#        life   w2->w4   changed/ops = 0.26 -> 0.27   ✓ 约掉
#        weiqi  w2->w4   changed/ops = 1.00 -> 1.00   ✓ 约掉
#        codetrace        changed/ops = 0.95 -> 0.53   ✗ 不约掉
#
#    codetrace 的赋值互相覆盖，chain_depth 一加，最终 diff 就看不见中间操作。
#    **所以该用 `ops_total`，不是 `changed_fields`。**
#
# 2. **我只算了工作量项，忘了这几档还带 defer。** §2 的结论恰恰是机制**不被吸收**
#    （实测让 eps 再涨 1.9–9.6x）——那是该文自己写明的，我却漏掉了。
#
# 两处一起改正后重算（以 ops 为 w，从 `w2s200` 的 q=0.0028 反解 eps=0.00070，
# ops=12，再乘机制因子 1.9–9.6x）：**预测 q ∈ [0.016, 0.078]，实测 q ∈ [0.016, 0.257]，重叠。**
# 定律不需要例外。

# codetrace 的 defer（2026-08-03）：让机制维度不再只有 ledger 一个域。
#
# 此前 `defer/undo/loop` 只在 ledger 实现，`event` 只在 life/mines/othello/weiqi，
# 后果是「机制影响」这条结论**只在 life+event 上量到过**（见 doc/step-scaling-draft-2026-08-03.md）。
# codetrace 的语义最干净：赋值语句 d 步后才生效，状态因此要同时带已提交的 env 与在飞队列。
# 时钟顺序与 ledger 一致（先推进、再结算、最后执行本步），并写进规则文本——
# 07-30 那轮实验就被时钟歧义污染过。
# codetrace 的 undo（2026-08-05）：让**第二个**机制也不再只有 ledger 一个域。
#
# 此前 `undo` 与 `loop` 都只在 ledger 实现，后果与 defer 当初一样——「机制影响」这类结论
# 无法区分「机制本身」与「ledger 这个域」。codetrace 的 undo 语义很干净：`undo k` 按 LIFO
# 恢复最近 k 条改动的变量值。
#
# 关键设计是那个**封存的副作用**：`writes`（累计子操作数）**不随 undo 回退**。
# 没有它，undo 就等价于「快照整个状态再还原」，模型不需要理解语义、存一份旧状态就能过。
# 与 ledger 的「手续费不退」同构。
CODETRACE_UNDO: dict[str, dict[str, Knobs]] = {
    "codetrace": {
        # `loop`（2026-08-05）：三个机制现在都不只在 ledger。`repeat i n` 用**当前值**重放
        # recent 里的语句，所以效果通常与它当初执行时不同——这是 loop 要测的东西。
        # 实测 16 实例平坦度 1.04x（ledger 的同名格是 1.10x，两个都可用于形状估计）。
        "w2s48+loop": Knobs(steps_max=48, state_width=8, chain_depth=4, extra={
            "nvars": 8,
            "mech_pin": "loop",
            "mech_params": {"loop": {"rate": 0.35, "max_recent": 3}},
            "output_budget": 262144,
        }),
        # 三机制叠加：闸门 i 与闸门 b 都过（回归测试钉住）
        "w2s48+defer,undo,loop": Knobs(steps_max=48, state_width=8, chain_depth=4, extra={
            "nvars": 8,
            "mech_set": ["defer", "undo", "loop"],
            "mech_params": {"defer": {"rate": 0.25, "max_delay": 4},
                            "undo": {"rate": 0.25, "max_undo_depth": 3},
                            "loop": {"rate": 0.25, "max_recent": 3}},
            "output_budget": 262144,
        }),
        "w2s48+undo": Knobs(steps_max=48, state_width=8, chain_depth=4, extra={
            "nvars": 8,
            "mech_pin": "undo",
            "mech_params": {"undo": {"rate": 0.35, "max_undo_depth": 3}},
            "output_budget": 262144,
        }),
        # 两个机制叠加：一批到期结算算一条可回退记录，语义仍然确定（回归测试钉住）
        "w2s48+defer,undo": Knobs(steps_max=48, state_width=8, chain_depth=4, extra={
            "nvars": 8,
            "mech_set": ["defer", "undo"],
            "mech_params": {"defer": {"rate": 0.30, "max_delay": 4},
                            "undo": {"rate": 0.30, "max_undo_depth": 3}},
            "output_budget": 262144,
        }),
    },
}

CODETRACE_DEFER: dict[str, dict[str, Knobs]] = {
    "codetrace": {
        "w2s48+defer": Knobs(steps_max=48, state_width=8, chain_depth=4, extra={
            "nvars": 8, "mech_pin": "defer",
            "mech_params": {"defer": {"rate": 0.35, "max_delay": 4}},
            # 快照多了 clock 与 pending，pending 里是完整语句文本，比纯 env 贵得多
            "output_budget": 262144}),
    },
}

for _cat, _cells in CODETRACE_UNDO.items():
    CELLS.setdefault(_cat, {}).update(_cells)

for _cat, _cells in CODETRACE_DEFER.items():
    CELLS.setdefault(_cat, {}).update(_cells)

for _cat, _cells in REHEARSAL_CONTROL.items():
    CELLS.setdefault(_cat, {}).update(_cells)

# event_tier 的键是 "域/格"，摊平后按域注册
for _spec, _k in LONG150_REST.pop("event_tier", {}).items():
    _d, _c = _spec.split("/", 1)
    CELLS.setdefault(_d, {})[_c] = _k

for _cat, _cells in LONG150_REST.items():
    # life48 这个键装的是 life 的短程格（域名仍是 life），别按键名当成新域
    CELLS.setdefault("life" if _cat == "life48" else _cat, {}).update(_cells)

for _cat, _cells in LONG150_CANDIDATES.items():
    CELLS.setdefault(_cat, {}).update(_cells)

for _cat, _cells in WEAK48.items():
    CELLS.setdefault(_cat, {}).update(_cells)

for _cat, _cells in POWERED200.items():
    CELLS.setdefault(_cat, {}).update(_cells)

for _cat, _cells in POWERED150.items():
    CELLS.setdefault(_cat, {}).update(_cells)

for _cat, _cells in LONG_BREAKING.items():
    CELLS.setdefault(_cat, {}).update(_cells)

for _cat, _cells in EVENT_RATES.items():
    CELLS.setdefault(_cat, {}).update(_cells)

for _cat, _cells in TIERS48.items():
    CELLS.setdefault(_cat, {}).update(_cells)

for _cat, _cells in FRONTIER48.items():
    CELLS.setdefault(_cat, {}).update(_cells)

for _cat, _cells in LONG.items():
    CELLS.setdefault(_cat, {}).update(_cells)

for _cat, _cells in RELEASE48.items():
    CELLS.setdefault(_cat, {}).update(_cells)


for _cat, _cells in LADDER3.items():
    CELLS.setdefault(_cat, {}).update(_cells)

# 机制叠加格（第三层）。pin = 受控测量（只开一个机制，与 medium 同参数对照）；
# mix = 发布版题库（每个实例独立抽取，得到一个混合分布）。
LADDER_DYN = {
    "ledger": {
        "w2s24+defer": Knobs(steps_max=24, state_width=17, chain_depth=4, extra={
            "n_accounts": 8, "mech_pin": "defer",
            "mech_params": {"defer": {"rate": 0.45, "max_delay": 3}}}),
        "w2s24+undo": Knobs(steps_max=24, state_width=17, chain_depth=4, extra={
            "n_accounts": 8, "mech_pin": "undo",
            "mech_params": {"undo": {"rate": 0.35, "max_undo_depth": 3}}}),
        "w2s24+loop": Knobs(steps_max=24, state_width=17, chain_depth=4, extra={
            "n_accounts": 8, "mech_pin": "loop",
            "mech_params": {"loop": {"rate": 0.35, "max_recent": 3}}}),
        "w2s24+defer,undo,loop": Knobs(steps_max=24, state_width=17, chain_depth=4, extra={
            "n_accounts": 8,
            "mech_mix": {"defer": 0.5, "undo": 0.5, "loop": 0.5},
            "mech_params": {"defer": {"rate": 0.3, "max_delay": 3},
                            "undo": {"rate": 0.25, "max_undo_depth": 3},
                            "loop": {"rate": 0.25, "max_recent": 3}}}),
    },
}

for _cat, _cells in LADDER_DYN.items():
    CELLS.setdefault(_cat, {}).update(_cells)

# Research-only scaling cells.  These are generated in memory by the runners
# and are intentionally not part of the released 3x3 suite until model-side
# dynamic range and statistical power have been measured.
SCALING_CELLS: dict[str, dict[str, Knobs]] = {
    "life": {
        "w4s24": Knobs(
            steps_max=24,
            state_width=400,
            change_rate_target=0.15,
            extra={"h": 20, "w": 20, "density": 0.38},
        ),
        "w5s24": Knobs(
            steps_max=24,
            state_width=576,
            change_rate_target=0.15,
            extra={"h": 24, "w": 24, "density": 0.38},
        ),
        "w6s24": Knobs(
            steps_max=24,
            state_width=1024,
            change_rate_target=0.15,
            extra={"h": 32, "w": 32, "density": 0.38},
        ),
    },
    "codetrace": {
        "w4s24": Knobs(
            steps_max=24, state_width=8, chain_depth=20, extra={"nvars": 8}
        ),
        "w5s24": Knobs(
            steps_max=24, state_width=8, chain_depth=32, extra={"nvars": 8}
        ),
        "w6s24": Knobs(
            steps_max=24, state_width=8, chain_depth=64, extra={"nvars": 8}
        ),
    },
    "ledger": {
        "w2s24+defer@accum": Knobs(
            steps_max=24,
            state_width=25,
            chain_depth=8,
            extra={
                "n_accounts": 12,
                "mech_pin": "defer",
                "mech_params": {
                    "defer": {
                        "rate": 1.0,
                        "fixed_delay": 12,
                        "max_delay": 12,
                        "force_schedule": True,
                    }
                },
            },
        ),
        "w3s24+defer": Knobs(
            steps_max=24,
            state_width=33,
            chain_depth=10,
            extra={
                "n_accounts": 16,
                "mech_pin": "defer",
                "mech_params": {"defer": {"rate": 0.45, "max_delay": 4}},
            },
        ),
        "w3s24+defer,undo,loop": Knobs(
            steps_max=24,
            state_width=33,
            chain_depth=10,
            extra={
                "n_accounts": 16,
                "mech_mix": {"defer": 0.7, "undo": 0.7, "loop": 0.7},
                "mech_params": {
                    "defer": {"rate": 0.25, "max_delay": 4},
                    "undo": {"rate": 0.20, "max_undo_depth": 4},
                    "loop": {"rate": 0.20, "max_recent": 4},
                },
            },
        ),
        "w4s24+defer,undo,loop": Knobs(
            steps_max=24,
            state_width=49,
            chain_depth=20,
            extra={
                "n_accounts": 24,
                "mech_set": ["defer", "undo", "loop"],
                "mech_params": {
                    "defer": {"rate": 0.32, "max_delay": 6},
                    "undo": {"rate": 0.28, "max_undo_depth": 6},
                    "loop": {"rate": 0.28, "max_recent": 6},
                },
            },
        ),
    },
    "filesys": {
        "w4s24": Knobs(
            steps_max=24,
            state_width=75,
            extra={"prefer_recursive": 0.8, "max_nodes": 160, "output_budget": 131072},
        ),
        "w5s24": Knobs(
            steps_max=24,
            state_width=125,
            extra={
                "prefer_recursive": 0.95,
                "max_nodes": 320,
                "output_budget": 262144,
            },
        ),
        "w6s24@acl": Knobs(
            steps_max=24,
            state_width=80,
            chain_depth=49,
            implicitness=48,
            extra={
                "init_chain_depth": 48,
                "acl_cascade": True,
                "acl_rate": 1.0,
                "max_nodes": 160,
                # 实测快照 2942 tok/步 × 24 步 = 70,608；闸门 d 要求 2x 余量 ⇒ 需 141,216。
                # 原先声明 131,072 装不下，该格自加入起闸门 d 就不过（测试红）。
                "output_budget": 262144,
            },
        ),
        "w7s24@acl": Knobs(
            steps_max=24,
            state_width=80,
            chain_depth=392,
            implicitness=440,
            extra={
                "init_chain_depth": 48,
                "acl_cascade": True,
                "acl_rate": 1.0,
                "acl_rounds": 8,
                "max_nodes": 160,
                "output_budget": 262144,  # 同 w6s24@acl：70,608 tok x 2x 余量 = 141,216
            },
        ),
        "w6s24@acl-r2": Knobs(
            steps_max=24,
            state_width=80,
            chain_depth=98,
            implicitness=110,
            extra={
                "init_chain_depth": 48,
                "acl_cascade": True,
                "acl_rate": 1.0,
                "acl_rounds": 2,
                "max_nodes": 160,
                "output_budget": 262144,
            },
        ),
        "w6s24@acl-r2d24": Knobs(
            steps_max=24,
            state_width=80,
            chain_depth=50,
            implicitness=74,
            extra={
                "init_chain_depth": 24,
                "acl_cascade": True,
                "acl_rate": 1.0,
                "acl_rounds": 2,
                "max_nodes": 160,
                "output_budget": 131072,
            },
        ),
        "w6s24@acl-r2d36": Knobs(
            steps_max=24,
            state_width=80,
            chain_depth=74,
            implicitness=86,
            extra={
                "init_chain_depth": 36,
                "acl_cascade": True,
                "acl_rate": 1.0,
                "acl_rounds": 2,
                "max_nodes": 160,
                "output_budget": 131072,
            },
        ),
        "w6s24@acl-r2d42": Knobs(
            steps_max=24,
            state_width=80,
            chain_depth=86,
            implicitness=98,
            extra={
                "init_chain_depth": 42,
                "acl_cascade": True,
                "acl_rate": 1.0,
                "acl_rounds": 2,
                "max_nodes": 160,
                "output_budget": 131072,
            },
        ),
        "w6s24@acl-r4": Knobs(
            steps_max=24,
            state_width=80,
            chain_depth=196,
            implicitness=220,
            extra={
                "init_chain_depth": 48,
                "acl_cascade": True,
                "acl_rate": 1.0,
                "acl_rounds": 4,
                "max_nodes": 160,
                "output_budget": 262144,
            },
        ),
        "w8s24@acl": Knobs(
            steps_max=24,
            state_width=80,
            chain_depth=784,
            implicitness=880,
            extra={
                "init_chain_depth": 48,
                "acl_cascade": True,
                "acl_rate": 1.0,
                "acl_rounds": 16,
                "max_nodes": 160,
                "output_budget": 262144,
            },
        ),
        "w6s24@aclscan-r1n64": Knobs(
            steps_max=24,
            state_width=85,
            chain_depth=64,
            implicitness=64,
            extra={
                "acl_scan": True,
                "acl_scan_rate": 1.0,
                "acl_scan_rounds": 1,
                "acl_scan_count": 64,
                "max_nodes": 120,
                "output_budget": 131072,
            },
        ),
        "w7s24@aclscan-r2n64": Knobs(
            steps_max=24,
            state_width=85,
            chain_depth=128,
            implicitness=128,
            extra={
                "acl_scan": True,
                "acl_scan_rate": 1.0,
                "acl_scan_rounds": 2,
                "acl_scan_count": 64,
                "max_nodes": 120,
                "output_budget": 131072,
            },
        ),
        "w8s24@aclscan-r3n64": Knobs(
            steps_max=24,
            state_width=85,
            chain_depth=192,
            implicitness=192,
            extra={
                "acl_scan": True,
                "acl_scan_rate": 1.0,
                "acl_scan_rounds": 3,
                "acl_scan_count": 64,
                "max_nodes": 120,
                "output_budget": 131072,
            },
        ),
        "w9s24@aclscan-r4n64": Knobs(
            steps_max=24,
            state_width=85,
            chain_depth=256,
            implicitness=256,
            extra={
                "acl_scan": True,
                "acl_scan_rate": 1.0,
                "acl_scan_rounds": 4,
                "acl_scan_count": 64,
                "max_nodes": 120,
                "output_budget": 131072,
            },
        ),
        "w10s24@aclscan-r5n64": Knobs(
            steps_max=24,
            state_width=85,
            chain_depth=320,
            implicitness=320,
            extra={
                "acl_scan": True,
                "acl_scan_rate": 1.0,
                "acl_scan_rounds": 5,
                "acl_scan_count": 64,
                "max_nodes": 120,
                "output_budget": 131072,
            },
        ),
        "w11s24@aclscan-r6n64": Knobs(
            steps_max=24,
            state_width=85,
            chain_depth=384,
            implicitness=384,
            extra={
                "acl_scan": True,
                "acl_scan_rate": 1.0,
                "acl_scan_rounds": 6,
                "acl_scan_count": 64,
                "max_nodes": 120,
                "output_budget": 131072,
            },
        ),
        # Data-dependent pointer chasing.  These cells keep the exact same
        # fixed-width snapshot and vary only H, unlike the algebraically
        # compressible fixed-order acl-scan ladder.
        "w6s24@aclwalk-h64n64": Knobs(
            steps_max=24,
            state_width=85,
            chain_depth=64,
            implicitness=64,
            extra={
                "acl_walk": True,
                "acl_walk_rate": 1.0,
                "acl_walk_hops": 64,
                "acl_walk_count": 64,
                "max_nodes": 120,
                "output_budget": 131072,
            },
        ),
        "w7s24@aclwalk-h128n64": Knobs(
            steps_max=24,
            state_width=85,
            chain_depth=128,
            implicitness=128,
            extra={
                "acl_walk": True,
                "acl_walk_rate": 1.0,
                "acl_walk_hops": 128,
                "acl_walk_count": 64,
                "max_nodes": 120,
                "output_budget": 131072,
            },
        ),
        "w8s24@aclwalk-h256n64": Knobs(
            steps_max=24,
            state_width=85,
            chain_depth=256,
            implicitness=256,
            extra={
                "acl_walk": True,
                "acl_walk_rate": 1.0,
                "acl_walk_hops": 256,
                "acl_walk_count": 64,
                "max_nodes": 120,
                "output_budget": 131072,
            },
        ),
    },
    "mines": {
        "w4s20": Knobs(
            steps_max=20,
            state_width=576,
            extra={"h": 24, "w": 24, "mine_density": 0.18, "fill_band": (40, 100)},
        ),
        "w5s20@serial": Knobs(
            steps_max=20,
            state_width=1600,
            extra={
                "h": 40,
                "w": 40,
                "mine_density": 0.18,
                "fill_band": (8, 40),
                "clicks_per_step": 4,
            },
        ),
    },
    "othello": {
        "w4s20": Knobs(
            steps_max=20,
            state_width=145,
            extra={"n": 12, "prefer_high_flips": True, "plies_per_step": 6},
        ),
        "w5s20": Knobs(
            steps_max=20,
            state_width=257,
            extra={"n": 16, "prefer_high_flips": True, "plies_per_step": 10},
        ),
        "w6s20": Knobs(
            steps_max=20,
            state_width=401,
            extra={"n": 20, "prefer_high_flips": True, "plies_per_step": 16},
        ),
    },
    "weiqi": {
        "w4s24": Knobs(
            steps_max=24,
            state_width=292,
            extra={"n": 17, "prefer_captures": True, "plies_per_step": 10},
        ),
    },
    "s5perm": {
        "w4s24": Knobs(
            steps_max=24,
            state_width=80,
            extra={"blocks": 16, "ops_per_step": 10},
        ),
        "w5s24": Knobs(
            steps_max=24,
            state_width=120,
            extra={"blocks": 24, "ops_per_step": 16},
        ),
        "w5s24@serial": Knobs(
            steps_max=24,
            state_width=40,
            extra={"blocks": 8, "ops_per_step": 32, "active_blocks_per_step": 4},
        ),
        "w6s24@serial": Knobs(
            steps_max=24,
            state_width=5,
            extra={"blocks": 1, "ops_per_step": 64, "active_blocks_per_step": 1},
        ),
        "w7s24@serial": Knobs(
            steps_max=24,
            state_width=5,
            extra={"blocks": 1, "ops_per_step": 128, "active_blocks_per_step": 1},
        ),
        "w8s24@cascade": Knobs(
            steps_max=24,
            state_width=40,
            chain_depth=128,
            implicitness=128,
            extra={
                "blocks": 8,
                "action_mode": "cascade",
                "cascade_rounds": 8,
            },
        ),
        "w9s24@cascade": Knobs(
            steps_max=24,
            state_width=40,
            chain_depth=256,
            implicitness=256,
            extra={
                "blocks": 8,
                "action_mode": "cascade",
                "cascade_rounds": 16,
            },
        ),
        "w8s24@cascade-r12": Knobs(
            steps_max=24,
            state_width=40,
            chain_depth=192,
            implicitness=192,
            extra={
                "blocks": 8,
                "action_mode": "cascade",
                "cascade_rounds": 12,
            },
        ),
    },
}

for _cat, _cells in SCALING_CELLS.items():
    CELLS.setdefault(_cat, {}).update(_cells)


# 旧格名 -> 新格名（按域）。新名把两条正交轴写进 id：w{每步工作量档}s{步数}[+机制][@变体]。
# 旧名保留为别名：并行 session 的命令与归档结果仍可解析。
# 各域三级阶梯的规范步数（难度靠每步工作量，步数刻意固定）
CANONICAL_STEPS: dict[str, int] = {
    "life": 24, "ledger": 24, "filesys": 24, "codetrace": 24,
    "mines": 20, "othello": 20, "weiqi": 24, "s5perm": 24,
}


def _build_cell_aliases() -> dict[str, dict[str, str]]:
    """旧格名 -> 新格名。

    旧的 easy/medium/hard 来自三级阶梯，各域的步数是固定的（见 CANONICAL_STEPS），
    所以别名必须按**规范步数**映射；按字典顺序取第一个会指到长度变体上
    （曾把 gol/medium 指到 w2s64 而不是 w2s24）。
    """
    legacy = {"tiny": "w0", "easy": "w1", "medium": "w2", "mid": "w2",
              "hard": "w3", "xhard": "w4", "ultra": "w5"}
    out: dict[str, dict[str, str]] = {}
    for cat, cells in CELLS.items():
        steps = CANONICAL_STEPS[cat]
        m: dict[str, str] = {}
        for old, w in legacy.items():
            cand = f"{w}s{steps}"
            if cand in cells:
                m[old] = cand
        for name in cells:
            if name.endswith("+defer@accum"):
                m["accum_defer"] = name
            elif name.startswith("w2s") and name.endswith("+defer"):
                m.setdefault("medium_defer", name)
            elif name.startswith("w2s") and name.endswith("+undo"):
                m.setdefault("medium_undo", name)
            elif name.startswith("w2s") and name.endswith("+loop"):
                m.setdefault("medium_repeat", name)
            elif name.startswith("w2s") and name.endswith("+defer,undo,loop"):
                m.setdefault("medium_mix", name)
            elif name.startswith("w3s") and name.endswith("+defer"):
                m.setdefault("hard_defer", name)
            elif name.startswith("w3s") and name.endswith("+defer,undo,loop"):
                m.setdefault("hard_mix", name)
        out[cat] = m
    return out


CELL_ALIASES: dict[str, dict[str, str]] = _build_cell_aliases()
_WARNED: set[str] = set()


def cell_of(domain: str, knobs: dict) -> str | None:
    """按 knobs 反查格名。

    记录进结果行的格名应当描述**实例本身**，而不是命令行旗标：`--cells` 不给时
    `cases_for_cell` 会按入库顺序取前 N 条，可能横跨 w1/w2/w3 三个难度，此时旗标是
    None，若直接落盘就只能退化成步数——而三级阶梯的步数刻意相同，于是分析脚本把三
    个难度合并成一行。

    比较必须走 `canon`，不能用 `==` 比 dict：`knobs` 来自入库 jsonl，而 **JSON 没有元组**。
    `mines` 三个阶梯格的 `fill_band` 在格定义里写成元组 `(2, 6)`，读回来是列表 `[2, 6]`，
    于是 `asdict(k) == knobs` 恒为假、**整个域反查不到格名**，分析脚本又退化成按步数分组，
    把该域所有格合并成一行——正是本函数要消掉的那个假象。实测：修复前 mines 的 59 个入库
    实例全部返回 None。
    """
    from task_generator.core.util import canon

    dom = resolve_domain(domain)
    want = canon(knobs)
    hits = {n for n, k in CELLS.get(dom, {}).items() if canon(k) == want}
    hits |= {n for n, k in SCALING_CELLS.get(dom, {}).items() if canon(k) == want}
    return sorted(hits)[0] if hits else None


def resolve_domain(name: str) -> str:
    """把旧域名解析成新域名，并只提示一次。"""
    if name in DOMAINS:
        return name
    new = DOMAIN_ALIASES.get(name)
    if new is None:
        raise KeyError(f"未知域 {name!r}；可用：{sorted(DOMAINS)}")
    if name not in _WARNED:
        _WARNED.add(name)
        print(f"[命名] 域 {name!r} 已改名为 {new!r}（旧名仍可用，见 doc/naming-plan.md）")
    return new


def resolve_cell(category: str, cell: str) -> str:
    """把旧格名解析成新格名（w{工作量}s{步数}[+机制][@变体]）。"""
    cat = resolve_domain(category)
    cells = CELLS[cat]
    if cell in cells:
        return cell
    new = CELL_ALIASES.get(cat, {}).get(cell)
    if new is None:
        raise KeyError(f"{cat} 无格 {cell!r}；可用：{sorted(cells)}")
    key = f"{cat}/{cell}"
    if key not in _WARNED:
        _WARNED.add(key)
        print(f"[命名] 格 {cat}/{cell} 已改名为 {new!r}（旧名仍可用）")
    return new


def cell_knobs(category: str, cell: str):
    """取格参数，接受新旧两种名字。"""
    cat = resolve_domain(category)
    return CELLS[cat][resolve_cell(cat, cell)]
