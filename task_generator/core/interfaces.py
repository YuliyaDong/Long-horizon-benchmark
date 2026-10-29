"""LHEF 核心接口契约。

规范见 doc/lhef-task-spec.md。一条总原则：

    任务 = 确定性转移系统 + 三档判分通道。
    协议（可见历史 m / 投票 k / 寄存器宽度 r / 思考预算 b）属于 eval/runner，不属于任务。

所有 generator 与 oracle 必须是纯函数：无网络、无时钟、无全局随机源，随机性只从
显式传入的 seed 派生。违反这一点会让 instance_id 失去可重放性。

状态必须是 JSON 原生结构（dict / list / int / str / bool / None），这样 trace 可以直接
序列化、可以用 canonical JSON 做相等比较与周期检测。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

State = Any  # JSON 原生
Action = Any  # JSON 原生


@dataclass(frozen=True)
class RuleSpec:
    """规则是数据，不是代码。

    反事实臂 = 只改 params 里的一行（B3/S23 -> B36/S23、反向透支策略、反常权限语义）；
    留出内核 = 一组不公开的 params（放 heldout/，永不进主仓）。
    """

    name: str
    params: dict[str, Any] = field(default_factory=dict)
    counterfactual: bool = False
    kernel_class: str = "unsolvable"  # "solvable" | "unsolvable"


@dataclass(frozen=True)
class Knobs:
    """统一难度轴。所有域必须映射到这套名字，否则二维扫描无法跨域对齐。"""

    steps_max: int
    state_width: int
    change_rate_target: float = 0.0
    chain_depth: int = 1
    implicitness: int = 1
    notation: str = "default"
    extra: dict[str, Any] = field(default_factory=dict)  # 域特有旋钮


@dataclass
class Measured:
    """生成期测得的实例属性。用于分层与闸门，不依赖任何模型表现。"""

    mean_changed_fields: float
    min_changed_fields: int
    max_changed_fields: int
    change_rate: float
    copy_forward_survives: int
    cycle_detected_at: int | None
    tok_per_step: dict[str, int]
    oracle_runtime_ms: float
    # 机制叠加层的**实测用量**（抽中不等于真的出现过），分析按此切片
    mech_active: str = "none"
    mech_used: dict[str, int] = field(default_factory=dict)
    # 闸门 h：签名通道对各扰动族的漏检率（越低越好，上限 5%）
    sig_miss: dict[str, float] = field(default_factory=dict)
    # 闸门 d 实际使用的输出预算（格可显式声明，运行期强制）
    output_budget: int = 0
    # Seed-specific structural workload profile.  This is deliberately
    # separate from the declared difficulty spec shared across seeds.
    workload_profile: dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskInstance:
    instance_id: str
    domain: str
    generator_version: str
    seed: int
    rule: RuleSpec
    knobs: Knobs
    measured: Measured
    trace_sha256: str
    steps: int
    actions: Sequence[Action] | None = None
    difficulty_spec: dict[str, Any] = field(default_factory=dict)
    difficulty_spec_id: str = ""
    workload_profile_id: str = ""
    gates: dict[str, bool] = field(default_factory=dict)
    gate_notes: dict[str, str] = field(default_factory=dict)


class TransitionSystem(Protocol):
    """确定性物理。step() 是唯一真值来源——任何判分通道都必须由它派生。"""

    domain: str
    rule: RuleSpec

    def initial(self) -> State: ...

    def step(self, s: State, a: Action | None) -> State:
        """纯函数状态转移。自治系统忽略 a。"""
        ...

    def step_alt(self, s: State, a: Action | None) -> State:
        """第二个独立实现（不同算法），仅供闸门 b 交叉验证。"""
        ...

    # ---- 给模型看的文本 ----
    def rules_prompt(self) -> str:
        """完整、自足的规则说明（含反事实规则的显式声明）。"""
        ...

    def render(self, s: State, notation: str = "default") -> str: ...

    def render_action(self, a: Action) -> str: ...

    def parse_state(self, text: str, notation: str = "default") -> State | None:
        """把模型输出的状态文本解析回状态对象；无法解析返回 None。

        契约：`parse_state(render(s)) == gradable(s)` 对轨迹上每个 s 成立（闸门 i）。
        头条判分是 `canon(parse_state(reply)) == canon(gradable(truth))`——先解析再比
        规范序列化，而不是比文本，这样合法的格式变体不会误判，且能对解析结果跑不变量。
        """
        ...

    def gradable(self, s: State) -> State:
        """可判分投影：默认就是状态本身。

        若某域的渲染包含派生信息（扫雷显示的数字），投影应把它也纳入，
        否则模型算错数字却不被判错。若某域的状态含**未渲染**字段，
        要么把它渲染出来，要么在此投影里剔除——不可留下判不到的字段。
        """
        return s

    # ---- 三档判分通道 ----
    def signature(self, s: State) -> list[int]:
        """主通道：紧凑近充分统计量。抗抄写、不泄露关注点、不引入额外算术负担。"""
        ...

    def signature_prompt(self) -> str:
        """告诉模型签名格式（例："每行存活数，20 个整数，空格分隔"）。"""
        ...

    def probe(self, s: State, rng) -> tuple[str, str]:
        """第三通道：返回 (问题, 标准答案字符串)。"""
        ...

    def affordances(self, s: State) -> list[Action]:
        """当前所有合法动作；用于量化"写而不读"。无动作的自治系统返回 []。"""
        ...

    def invariants(self, s: State) -> None:
        """域不变量自检，违反即 raise（闸门 g）。"""
        ...

    def changed_fields(self, a: State, b: State) -> int:
        """两状态间变更字段数（闸门 c/f 与 change_rate 用）。"""
        ...

    def n_fields(self, s: State) -> int:
        """状态字段总数（state_width 的实测值）。"""
        ...


class TaskGenerator(Protocol):
    """纯函数生成器。同 seed 同 knobs 必须逐位可重放。"""

    domain: str
    version: str
    default_rule: RuleSpec

    def build(self, seed: int, knobs: Knobs, rule: RuleSpec) -> TransitionSystem:
        """构造转移系统（含初始状态所需的一切随机内容）。"""
        ...

    def actions(self, system: TransitionSystem, seed: int, knobs: Knobs) -> list[Action] | None:
        """生成动作序列；自治系统返回 None。

        注意：步数是判分窗口而非生成参数——只生成 steps_max 长度，前缀在判分时切
        （spec §5.1）。据此一条 run 即给出一整条生存曲线。
        """
        ...
