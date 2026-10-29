"""代码执行追踪：唯一与生产语义直接同构的符号域。步 = 一条语句。

状态只含变量环境（不含 pc）——把"下一条执行哪句"直接给出，避免模型靠递增 pc 白拿分。
反事实旋钮：模数与 `+=` 的语义（LLMs Lean on Priors 表明语义突变会暴跌 40–60pt）。
"""

from __future__ import annotations

from ..core.interfaces import Knobs, RuleSpec
from ..core.util import rng_for

# 变量名表。**不许改这一行的长度** —— `w3s24`/`w3step24` 声明 `nvars=12` 而历史上被
# 静默截断成 8，它们的 3 个入库实例与 36 条记录 run 都是按 8 变量生成的，
# 扩长会让 `trace_sha256` 对不上（`test_codetrace_declared_width_matches_realized` 钉着这条，
# 2026-08-13 我扩到 16 时它当场拦下了）。
VARS = ["a", "b", "c", "d", "e", "f", "g", "h"]

# 要真正的状态宽度轴就用**独立的池**，由 `extra["wide_vars"]` 显式选择。
# 这样窄格（不设该标志）拿到的仍是 `VARS[:nvars]`，任务内容一字不变。
#
# 为什么需要它：`codetrace` 的 ops 阶梯会饱和（结论 X，局部指数掉到 0.46），
# 结构原因就是状态被钉在 8 个字段 —— ops 超过 8 之后必然覆盖已改过的变量。
# 实测扩到 16 个变量后两个旋钮变成**超加性**：ops16 单独 1.28×、nvars16 单独 1.26×，
# 叠加 1.95×（改动 5.69 → 11.08）。
VARS_WIDE = [chr(ord("a") + i) for i in range(16)]


class CodeSystem:
    domain = "codetrace"
    autonomous = False

    def __init__(self, nvars: int, init: dict[str, int], rule: RuleSpec,
                 wide: bool = False):
        # 宽池必须**显式**选，否则窄格的任务内容会变（见 VARS 上面的注释）。
        # 默认 False 是关键：漏传等于保持现状，而不是悄悄换池。
        pool = VARS_WIDE if wide else VARS
        # ⚠️ 这里**保持静默截断**，不抛异常：`w3s24`/`w3step24` 声明 nvars=12 而历史上
        # 被截成 8，它们的入库实例与 36 条记录 run 依赖这个行为。运行时区分不了
        # 「遗留格」与「新格」，所以守卫放在测试层
        # （`test_codetrace_declared_width_matches_realized` 用 LEGACY 白名单）。
        self.vars = pool[:nvars]
        self.init = init
        self.rule = rule
        self.mod = int(rule.params.get("modulus", 1000))
        self.aug_double = bool(rule.params.get("aug_assign_doubles", False))
        self.deferred = False      # 由 Generator.build 按 knobs 里的机制配置置位
        self.undoable = False
        self.max_undo = 3
        self.repeatable = False
        self.max_recent = 3

    @property
    def dynamic(self) -> bool:
        return self.deferred or self.undoable or self.repeatable

    @property
    def headline_channel(self) -> str:
        """动态状态用精确比对。`pending` 是有序嵌套结构，签名（只有变量值）是它的有损投影，
        拿签名报状态精确的地平线不成立——与 ledger 同一处理。"""
        return "exact" if self.dynamic else "signature"

    def initial(self):
        st = {"env": dict(self.init)}
        if self.deferred:
            st["clock"] = 0
            st["pending"] = []     # [[due_clock, [op,...]], ...]
        if self.repeatable:
            # 有界的近期语句表；`repeat` 按其中的编号引用（relay 臂也能维护）。
            # 只有普通语句进表，避免 repeat 递归引用自己。
            st["recent"] = []      # [[op, ...], ...]，最旧在前
        if self.undoable:
            # `log` 存**被覆盖前的旧值**（每次改动一条），`writes` 是累计赋值次数。
            # writes 是**封存的副作用**：undo 恢复变量，但不减少 writes——与 ledger 的
            # 「手续费不退」同构。这一条让「快照整个状态再还原」这种取巧做法失效。
            st["log"] = []         # [[[var, old_value], ...], ...]，最旧在前
            st["writes"] = 0
        return st

    def _record(self, st, before, after, ops_n):
        """把一次改动记进 undo 日志，并累加封存的 `writes`。"""
        if not self.undoable:
            return
        entry = [[k, before[k]] for k in self.vars if before[k] != after[k]]
        if entry:
            st["log"] = (st["log"] + [entry])[-self.max_undo:]
        st["writes"] = st["writes"] + ops_n

    def _val(self, env, t):
        return env[t] if isinstance(t, str) else int(t)

    def _apply(self, env, ops):
        for op in ops:
            k = op["k"]
            if k == "aug":  # x += expr / x -= expr
                rhs = self._val(env, op["rhs"])
                if self.aug_double:
                    rhs *= 2
                env[op["dst"]] = (env[op["dst"]] + (rhs if op["sign"] > 0 else -rhs)) % self.mod
            elif k == "mul":
                env[op["dst"]] = (env[op["dst"]] * op["c"]) % self.mod
            elif k == "set":  # x = y op z
                env[op["dst"]] = (
                    self._val(env, op["l"]) + op["sign"] * self._val(env, op["r"])
                ) % self.mod
            elif k == "swap":
                env[op["dst"]], env[op["src"]] = env[op["src"]], env[op["dst"]]
            elif k == "cond":  # if x > t: y += c else: y -= c
                c = op["c"] * (1 if env[op["cmp"]] > op["t"] else -1)
                env[op["dst"]] = (env[op["dst"]] + c) % self.mod
        return env

    def step(self, s, a):
        """机制 `defer`：语句的效果 k 步后才落地，所以状态里要同时带
        **已提交的 env** 与 **在飞队列**。顺序与 ledger 一致：先推进时钟、结算到期项，
        再执行本步动作——这个顺序必须在规则文本里写明，否则是 off-by-one 陷阱
        （07-30 那轮实验就被时钟歧义污染过）。
        """
        env = dict(s["env"])
        out = {}
        if self.repeatable:
            out["recent"] = [list(x) for x in s["recent"]]
        if self.undoable:
            out["log"] = [list(e) for e in s["log"]]
            out["writes"] = s["writes"]

        if self.deferred:
            clock = s["clock"] + 1
            pending = [list(x) for x in s["pending"]]
            due = [x for x in pending if x[0] <= clock]
            pending = [x for x in pending if x[0] > clock]
            # 一批到期结算算**一条**可回退记录（与 ledger 同一口径）
            for _at, ops in sorted(due, key=lambda x: x[0]):
                before = dict(env)
                env = self._apply(env, ops)
                self._record(out, before, env, len(ops))
            out["clock"] = clock
            out["pending"] = pending

        if a.get("op") == "schedule":
            out["pending"] = out["pending"] + [[out["clock"] + int(a["delay"]), a["ops"]]]
        elif a.get("op") == "undo":
            # 机制 `undo`：LIFO 撤销最近 k 条改动。**只恢复变量，不减少 `writes`**。
            k = min(int(a["k"]), len(out.get("log", [])))
            for _ in range(k):
                for var, old in reversed(out["log"].pop()):
                    env[var] = old
        elif a.get("op") == "repeat":
            # 机制 `loop`：把 recent 里编号 idx 的语句再执行 n 轮。**用当前值重算**，
            # 所以结果通常与它当初执行时不同——这正是 loop 要测的东西。
            before = dict(env)
            n_ops = 0
            for _round in range(int(a["rounds"])):
                for i in a["idx"]:
                    if 1 <= i <= len(s.get("recent", [])):
                        ops = s["recent"][i - 1]
                        env = self._apply(env, ops)
                        n_ops += len(ops)
            self._record(out, before, env, n_ops)
        else:
            before = dict(env)
            env = self._apply(env, a["ops"])
            self._record(out, before, env, len(a["ops"]))
            if self.repeatable:
                out["recent"] = (out["recent"] + [list(a["ops"])])[-self.max_recent:]
        out["env"] = env
        return out

    def _apply_alt(self, env, ops):
        prog = []
        for op in ops:
            k = op["k"]
            if k == "aug":
                m = 2 if self.aug_double else 1
                prog.append((op["dst"], lambda e, o=op, m=m: e[o["dst"]] + o["sign"] * m * self._val(e, o["rhs"])))
            elif k == "mul":
                prog.append((op["dst"], lambda e, o=op: e[o["dst"]] * o["c"]))
            elif k == "set":
                prog.append((op["dst"], lambda e, o=op: self._val(e, o["l"]) + o["sign"] * self._val(e, o["r"])))
            elif k == "swap":
                prog.append(("__swap__", op))
            elif k == "cond":
                prog.append((op["dst"], lambda e, o=op: e[o["dst"]] + o["c"] * (1 if e[o["cmp"]] > o["t"] else -1)))
        for dst, fn in prog:
            if dst == "__swap__":
                o = fn
                env[o["dst"]], env[o["src"]] = env[o["src"]], env[o["dst"]]
            else:
                env[dst] = fn(env) % self.mod
        return env

    def step_alt(self, s, a):
        """第二实现：语句编译成 (目标, lambda) 后逐个应用；`defer` 的时钟逻辑同样走一遍，
        否则闸门 b 在机制格上比的是两条不同语义。"""
        env = dict(s["env"])
        out = {}
        if self.repeatable:
            out["recent"] = [list(x) for x in s["recent"]]
        if self.undoable:
            out["log"] = [list(e) for e in s["log"]]
            out["writes"] = s["writes"]
        if self.deferred:
            clock = s["clock"] + 1
            keep, due = [], []
            for at, ops in s["pending"]:
                (due if at <= clock else keep).append([at, ops])
            for _at, ops in sorted(due, key=lambda x: x[0]):
                before = dict(env)
                env = self._apply_alt(env, ops)
                self._record(out, before, env, len(ops))
            out["clock"] = clock
            out["pending"] = keep
        if a.get("op") == "schedule":
            out["pending"] = out["pending"] + [[out["clock"] + int(a["delay"]), a["ops"]]]
        elif a.get("op") == "undo":
            # 第二实现走**整环境快照**而不是逐变量增量：同一语义的另一条路径。
            k = min(int(a["k"]), len(out.get("log", [])))
            for _ in range(k):
                snap = dict(env)
                for var, old in out["log"].pop():
                    snap[var] = old
                env = snap
        elif a.get("op") == "repeat":
            # 第二实现：先把要重放的语句**展平成一条序列**再整体执行，而不是逐轮嵌套循环。
            before = dict(env)
            flat = [ops for _r in range(int(a["rounds"])) for i in a["idx"]
                    if 1 <= i <= len(s.get("recent", [])) for ops in [s["recent"][i - 1]]]
            for ops in flat:
                env = self._apply_alt(env, ops)
            self._record(out, before, env, sum(len(o) for o in flat))
        else:
            before = dict(env)
            env = self._apply_alt(env, a["ops"])
            self._record(out, before, env, len(a["ops"]))
            if self.repeatable:
                out["recent"] = (out["recent"] + [list(a["ops"])])[-self.max_recent:]
        out["env"] = env
        return out

    # ---- 文本 ----
    def _defer_rules(self):
        if not self.deferred:
            return ""
        return (
            "\n\nSome statements are SCHEDULED instead of executed immediately. State therefore "
            "also carries `clock` (an integer) and `pending` (statements waiting to take effect).\n"
            "Each step, in this exact order:\n"
            "1. advance clock by 1;\n"
            "2. execute every pending statement whose due clock is now <= clock, in order of "
            "due clock, and remove it from pending;\n"
            "3. then handle this step's instruction. `Schedule for d step(s) later` places it in "
            "pending with due clock = (the clock AFTER step 1) + d; any other instruction "
            "executes immediately.\n"
            "Report `clock` and `pending` along with the variables."
        )

    def _undo_rules(self):
        if not self.undoable:
            return ""
        return (
            "\n\nSome instructions are `undo k`, which reverses the most recent k changes, "
            "most recent first. State therefore also carries `writes` (an integer) and `log` "
            "(the values that would be restored).\n"
            f"- `log` holds at most the last {self.max_undo} changes; the leftmost entry is the "
            "oldest. Each entry lists **only the variables that change actually modified**, "
            "with the value each had immediately before it, in the variable order given above. "
            "A variable whose value was unchanged by that change is **not** listed.\n"
            "- One instruction counts as one change no matter how many sub-operations it has, "
            "and each batch of scheduled statements that takes effect together likewise counts "
            "as one.\n"
            "- `writes` counts every sub-operation ever executed. **`undo` restores variables "
            "but does NOT decrease `writes`** — that count is never rolled back.\n"
            "- An undone change is removed from `log`.\n"
            "Report `writes` and `log` along with the variables."
        )

    def _loop_rules(self):
        if not self.repeatable:
            return ""
        return (
            "\n\nSome instructions are `repeat i1,i2,... n`, which re-executes the statements "
            "with those numbers in the `recent` table, in the order given, for n rounds (rounds "
            "also run in order). State therefore also carries `recent`.\n"
            f"- `recent` holds at most the last {self.max_recent} plain statements; number 1 is "
            "the oldest. Write each statement's sub-operations **separated by `; `**, exactly as "
            "many as the statement had, in their original order.\n"
            "- A repeated statement is re-evaluated with the **current** variable values, so its "
            "effect is usually different from when it first ran.\n"
            "- `repeat` itself does not enter `recent`, and neither do `undo` or scheduled "
            "statements.\n"
            "Report `recent` along with the variables."
        )

    def rules_prompt(self):
        aug = (
            "`x += y` means x = x + 2*y (note: this is NOT the usual meaning)"
            if self.aug_double else "`x += y` means x = x + y"
        )
        cf = (
            "\nNote: this language's semantics differ from common programming languages. "
            "Evaluate strictly according to the rules stated here."
            if self.rule.counterfactual else ""
        )
        return (
            f"This is an execution trace of a tiny language. Variables: {', '.join(self.vars)}, "
            "all integers.\n"
            f"- every arithmetic result is taken modulo {self.mod} (results stay in 0..{self.mod-1});\n"
            f"- {aug};\n"
            "- `x = y + z` / `x = y - z` are ordinary assignments; `x *= c` multiplies by a "
            "constant; `swap(x, y)` exchanges the values of two variables;\n"
            "- `if x > t: y += c else: y -= c` executes exactly one of the two branches;\n"
            "- one statement may contain several sub-operations, executed **in the order given**, "
            f"with each sub-operation seeing the result of the previous one.{cf}"
            + self._defer_rules()
            + self._undo_rules()
            + self._loop_rules()
            + self._state_format()
        )

    def _state_format(self):
        """把状态的**书写文法**明写出来——`ledger` 一直有这一段，codetrace 此前没有。

        2026-08-05 我给 codetrace 加 defer/undo/loop 时漏了这一段，代价是连着三次把
        「模型猜不到记法」误读成「这个机制极难」：

        1. `log` 该列哪些变量（只列被改动的？还是全部？）
        2. 长行折不折（一条 8 个子操作的 `recent` 很长）
        3. 条目编号写 `[1]` 还是 `1:`（模型选了后者，内容其余全对）

        三次的根因是同一个：**文法没写出来**。所以这里照 ledger 的做法，把每个动态字段的
        确切形状连例子一起给出。
        """
        if not self.dynamic:
            return ""
        fmt = ("\n\nState-format grammar (preserve this exact structure; write each field "
               "on a single line, and use the bracketed index form shown):")
        fmt += ("\n- the variables line first, e.g. "
                + " ".join(f"{v}=0" for v in self.vars) + ";")
        if self.deferred:
            fmt += ("\n- `clock=N`;"
                    "\n- `pending: none`, or "
                    "`pending: due@T: op; op` with entries separated by `; ` "
                    "(shown in increasing due-time order);")
        if self.undoable:
            fmt += ("\n- `writes=N`;"
                    "\n- `log: none`, or `log: [a=1 c=2] [b=3]` — one bracketed group per "
                    "logged change, oldest leftmost, each listing only the variables that "
                    "change modified with their previous values;")
        if self.repeatable:
            fmt += ("\n- `recent: none`, or `recent: [1]op; op [2]op` — the index in square "
                    "brackets, then that statement's sub-operations separated by `; `;")
        return fmt.rstrip(";") + "."

    def _render_loop(self, s):
        if not self.repeatable:
            return ""
        items = " ".join(
            f"[{i}]" + "; ".join(self._render_op(o) for o in ops)
            for i, ops in enumerate(s["recent"], start=1)
        ) or "none"
        return f"\nrecent: {items}"

    def _render_undo(self, s):
        if not self.undoable:
            return ""
        entries = " ".join(
            "[" + " ".join(f"{v}={old}" for v, old in e) + "]" for e in s["log"]
        ) or "none"
        return f"\nwrites={s['writes']}\nlog: {entries}"

    def render(self, s, notation="default"):
        base = " ".join(f"{k}={s['env'][k]}" for k in self.vars)
        if not self.dynamic:
            return base
        if not self.deferred:
            return base + self._render_undo(s) + self._render_loop(s)
        # 在飞队列必须**可见且可解析**，否则模型无法维护它、判分也无从比对
        items = "; ".join(
            f"due@{at}: " + ", ".join(self._render_op(o) for o in ops) for at, ops in s["pending"]
        ) or "none"
        return (f"{base}\nclock={s['clock']}\npending: {items}"
                + self._render_undo(s) + self._render_loop(s))

    def _render_op(self, op):
        k = op["k"]
        if k == "aug":
            return f"{op['dst']} {'+=' if op['sign'] > 0 else '-='} {op['rhs']}"
        if k == "mul":
            return f"{op['dst']} *= {op['c']}"
        if k == "set":
            return f"{op['dst']} = {op['l']} {'+' if op['sign'] > 0 else '-'} {op['r']}"
        if k == "swap":
            return f"swap {op['dst']} {op['src']}"
        return f"if {op['cmp']} > {op['t']}: {op['dst']} += {op['c']} else: {op['dst']} -= {op['c']}"

    def render_action(self, a):
        # `undo` / `repeat` 没有 `ops` 键，必须先分流。漏了这两支的代价：run 在**第一次**
        # 出现 undo/repeat 动作时 KeyError 崩掉，而闸门与单元测试都直接调 `step`、
        # 从不经过 `render_action`，所以一路绿灯。2026-08-05 实测 10 个分片全崩。
        if a.get("op") == "undo":
            k = int(a["k"])
            return f"undo {k}" if k != 1 else "undo 1"
        if a.get("op") == "repeat":
            idx = ",".join(str(i) for i in a["idx"])
            return f"repeat {idx} {int(a['rounds'])}"
        if a.get("op") == "schedule":
            body = "; ".join(self._render_op(o) for o in a["ops"])
            return (f"Schedule for {a['delay']} step(s) later (it will take effect then, "
                    f"not now): {body}")
        parts = []
        for op in a["ops"]:
            k = op["k"]
            if k == "aug":
                parts.append(f"{op['dst']} {'+=' if op['sign']>0 else '-='} {op['rhs']}")
            elif k == "mul":
                parts.append(f"{op['dst']} *= {op['c']}")
            elif k == "set":
                parts.append(f"{op['dst']} = {op['l']} {'+' if op['sign']>0 else '-'} {op['r']}")
            elif k == "swap":
                parts.append(f"swap({op['dst']}, {op['src']})")
            elif k == "cond":
                parts.append(
                    f"if {op['cmp']} > {op['t']}: {op['dst']} += {op['c']} else: {op['dst']} -= {op['c']}"
                )
        return "; ".join(parts)

    # 状态里各字段的行前缀。解析按**区段**切（从本前缀到下一个前缀），不按行切。
    FIELD_PREFIXES = ("clock=", "pending:", "writes=", "log:", "recent:")

    def parse_state(self, text, notation="default"):
        """按**区段**解析：每个字段从它的前缀一直取到下一个已知前缀（或文本末）。

        ## 为什么不能按行切（2026-08-05 实测）

        原先每个字段只取**一行**。而 `chain_depth=8` 的 `recent` 一条就有 8 个子操作、
        一行很长，模型会折行——于是 `recent_sizes` 从 `[8]` 被解析成 `[1]`，判成错。
        实测 gpt-5.5 在 `w2b8s200+loop` 上 14/14 条 run 第 1 步就这样失败。
        那测的是「会不会折行」，不是「有没有维护那张表」。

        按区段切之后，字段值可以横跨多行，而字段之间仍然分得开（前缀是关键字）。

        ## 变量值从**头部区段**取

        不是从全文取：`log` 里也是 `var=value`，扫全文会被日志里的旧值覆盖掉当前值。
        也不是只取第一行：那样模型把变量折行写就丢。头部 = 第一个已知前缀之前的全部文本。
        """
        import re

        body = text.strip()
        if not body:
            return None
        # 找出每个前缀的位置，按位置排序切区段
        marks = []
        for pre in self.FIELD_PREFIXES:
            i = body.find(pre)
            if i >= 0:
                marks.append((i, pre))
        marks.sort()
        head = body[: marks[0][0]] if marks else body
        section = {}
        for j, (i, pre) in enumerate(marks):
            stop = marks[j + 1][0] if j + 1 < len(marks) else len(body)
            section[pre] = body[i + len(pre) : stop].strip()

        env = {}
        vpat = "[" + "".join(self.vars) + "]"
        for k, v in re.findall(rf"\b({vpat})\s*=\s*(-?\d+)", head):
            env[k] = int(v)
        if set(env) != set(self.vars):
            return None
        if not self.dynamic:
            return {"env": env}

        out = {"env": env}
        if self.undoable:
            w, lg = section.get("writes="), section.get("log:")
            if w is None or lg is None:
                return None
            mw = re.match(r"-?\d+", w)
            if not mw:
                return None
            out["writes"] = int(mw.group(0))
            # 每条日志投影成「恢复几个变量」——与 pending/recent 同一原则：
            # 判「记住了几条、每条多宽」，不判我们的解析器认不认旧值的写法。
            out["log_sizes"] = [len(re.findall(rf"\b{vpat}\s*=\s*-?\d+", g))
                                for g in re.findall(r"\[([^\]]*)\]", lg)]
        if self.repeatable:
            rc = section.get("recent:")
            if rc is None:
                return None
            # 子操作以 `; ` 分隔（规则文本已写明），所以按分号数即可
            # 条目编号容忍 `[1]` / `1:` / `1.` 三种写法。文法里给的是 `[1]`，但一个
            # 只差记法的回复不该判错——实测 gpt-5.5 写的是 `1:`，八个子操作、顺序、分隔符
            # 全对，只有编号形式不同。判分要判「有没有维护那张表」，不是判记法。
            groups = re.split(r"\[\d+\]|(?:^|\n)\s*\d+\s*[:.]", rc)[1:]
            out["recent_sizes"] = [len([x for x in g.split(";") if x.strip()])
                                   for g in groups]
        if self.deferred:
            ck, pd = section.get("clock="), section.get("pending:")
            if ck is None or pd is None:
                return None
            mc = re.match(r"\d+", ck)
            if not mc:
                return None
            out["clock"] = int(mc.group(0))
            out["pending_due"] = sorted(int(x) for x in re.findall(r"due@\s*(\d+)", pd))
        return out

    def gradable(self, s):
        """可判分投影。`pending` 只投影成**到期时刻的有序表**——与 parse_state 对齐
        （闸门 i 要求 `parse_state(render(s)) == gradable(s)`）。这样判的是
        「在飞项的数量与到期时间对不对」，不去判我们自己解析器认不认 ops 的文本形式。"""
        if not self.dynamic:
            return s
        out = {"env": s["env"]}
        if self.undoable:
            out["writes"] = s["writes"]
            out["log_sizes"] = [len(e) for e in s["log"]]
        if self.repeatable:
            out["recent_sizes"] = [len(ops) for ops in s["recent"]]
        if self.deferred:
            out["clock"] = s["clock"]
            out["pending_due"] = sorted(at for at, _ops in s["pending"])
        return out

    # ---- 三档通道 ----
    def signature(self, s):
        base = [s["env"][k] for k in self.vars]
        if self.deferred:
            base = base + [s["clock"], len(s["pending"])]
        if self.undoable:
            base = base + [s["writes"], len(s["log"])]
        if self.repeatable:
            base = base + [len(s["recent"])]
        return base

    def signature_prompt(self):
        return (
            f"the current value of each variable in the order {', '.join(self.vars)}: "
            f"{len(self.vars)} integers separated by spaces"
        )

    def probe(self, s, rng):
        v = rng.choice(self.vars)
        return f"What is the current value of variable {v}? Answer with a single integer.", str(s["env"][v])

    def affordances(self, s):
        return [{"ops": [{"k": "aug", "dst": self.vars[0], "rhs": self.vars[1], "sign": 1}]}]

    def invariants(self, s):
        assert set(s["env"]) == set(self.vars)
        assert all(0 <= v < self.mod for v in s["env"].values()), "变量越界（应已取模）"
        if self.deferred:
            assert s["clock"] >= 0
            assert all(at > s["clock"] for at, _ops in s["pending"]), "已到期项没被结算"
        if self.undoable:
            assert s["writes"] >= 0
            assert len(s["log"]) <= self.max_undo, "undo 日志超过声明深度"
            assert all(e and all(v in self.vars for v, _o in e) for e in s["log"]), \
                "日志里有空条目或未知变量"
        if self.repeatable:
            assert len(s["recent"]) <= self.max_recent, "recent 表超过声明长度"
            assert all(ops for ops in s["recent"]), "recent 里有空语句"

    def changed_fields(self, a, b):
        n = sum(1 for k in self.vars if a["env"][k] != b["env"][k])
        if self.deferred and a.get("pending") != b.get("pending"):
            n += 1
        if self.undoable:
            n += (a.get("log") != b.get("log")) + (a.get("writes") != b.get("writes"))
        if self.repeatable and a.get("recent") != b.get("recent"):
            n += 1
        return n

    def n_fields(self, s):
        return (len(self.vars) + (2 if self.deferred else 0) + (2 if self.undoable else 0)
                + (1 if self.repeatable else 0))


class Generator:
    domain = "codetrace"
    version = "2.0.0"
    default_rule = RuleSpec("mod1000", {"modulus": 1000, "aug_assign_doubles": False})
    counterfactual_rule = RuleSpec(
        "mod97_double", {"modulus": 97, "aug_assign_doubles": True}, counterfactual=True
    )

    def build(self, seed, knobs: Knobs, rule: RuleSpec):
        nv = int(knobs.extra.get("nvars", 5))
        wide = bool(knobs.extra.get("wide_vars", False))
        pool = VARS_WIDE if wide else VARS
        rng = rng_for(seed, "code_init")
        init = {v: rng.randrange(0, 200) for v in pool[:nv]}
        sysm = CodeSystem(nv, init, rule, wide=wide)
        from ..core.mechanisms import resolve

        dyn = resolve("codetrace", knobs.extra, seed)
        sysm.deferred = "defer" in dyn
        sysm.undoable = "undo" in dyn
        sysm.max_undo = int((dyn.get("undo") or {}).get("max_undo_depth", 3))
        sysm.repeatable = "loop" in dyn
        sysm.max_recent = int((dyn.get("loop") or {}).get("max_recent", 3))
        return sysm

    def actions(self, system: CodeSystem, seed, knobs: Knobs):
        rng = rng_for(seed, "code_acts")
        from ..core.mechanisms import resolve

        _dyn = resolve("codetrace", knobs.extra, seed)
        _cfg = _dyn.get("defer") or {}
        _defer_rate = float(_cfg.get("rate", 0.0)) if "defer" in _dyn else 0.0
        _max_delay = int(_cfg.get("max_delay", 3))
        _ucfg = _dyn.get("undo") or {}
        _undo_rate = float(_ucfg.get("rate", 0.0)) if "undo" in _dyn else 0.0
        _lcfg = _dyn.get("loop") or {}
        _loop_rate = float(_lcfg.get("rate", 0.0)) if "loop" in _dyn else 0.0
        st = system.initial()
        acts = []
        for _ in range(knobs.steps_max):
            for _try in range(30):
                ops = []
                for _ in range(max(1, knobs.chain_depth)):
                    kind = rng.random()
                    dst = rng.choice(system.vars)
                    other = rng.choice([v for v in system.vars if v != dst])
                    if kind < 0.35:
                        ops.append({"k": "aug", "dst": dst, "rhs": other, "sign": rng.choice([1, -1])})
                    elif kind < 0.5:
                        ops.append({"k": "mul", "dst": dst, "c": rng.randrange(2, 7)})
                    elif kind < 0.7:
                        ops.append(
                            {"k": "set", "dst": dst, "l": other, "r": rng.randrange(1, 60), "sign": rng.choice([1, -1])}
                        )
                    elif kind < 0.85:
                        ops.append({"k": "swap", "dst": dst, "src": other})
                    else:
                        ops.append(
                            {"k": "cond", "dst": dst, "cmp": other, "t": rng.randrange(20, 180), "c": rng.randrange(3, 40)}
                        )
                a = {"ops": ops}
                # 机制 `defer`：按 rate 把这条语句改成「d 步后生效」。
                # 用 `schedule` 时本步不改 env，只入队——所以 changed_fields 的非 no-op
                # 检查必须走完整的 step（它会把 pending 的变化也算进去）。
                if _defer_rate and rng.random() < _defer_rate:
                    a = {"op": "schedule",
                         "delay": rng.randrange(1, _max_delay + 1),
                         "ops": ops}
                # 机制 `undo`：日志非空时按 rate 改成撤销最近 j 条。
                # 撤销必须真的改变状态（日志为空时是 no-op），所以放在非 no-op 检查之内。
                elif _undo_rate and st.get("log") and rng.random() < _undo_rate:
                    a = {"op": "undo", "k": rng.randrange(1, len(st["log"]) + 1)}
                # 机制 `loop`：recent 非空时按 rate 改成重放其中若干条若干轮
                elif _loop_rate and st.get("recent") and rng.random() < _loop_rate:
                    m = len(st["recent"])
                    pick = rng.sample(range(1, m + 1), rng.randrange(1, min(m, 2) + 1))
                    a = {"op": "repeat", "idx": sorted(pick), "rounds": rng.randrange(1, 3)}
                if system.changed_fields(st, system.step(st, a)) > 0:
                    break
            acts.append(a)
            st = system.step(st, a)
        return acts


GEN = Generator()
