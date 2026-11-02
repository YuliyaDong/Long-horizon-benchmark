"""账本/库存：外部效度锚。append-only 交易流 + 派生不变量（余额、冻结、手续费）。

与生产语义同构——"订单取消/退款/库存扣减"正是 agent 在生产里出事的地方。
守恒律（总额 + 手续费恒定）让不变量检查很强：任何算错都可能破坏守恒。

**动态性机制**（doc/dynamics-extension-plan.md，按实例可选启用）：
- M1 延迟生效：`schedule` 指令的分腿在 d 步后才落地，状态里带 `pending` 队列；
- M3 回退：`undo k` 撤销最近 k 笔已生效交易，但**已收手续费不退**（语义回滚陷阱：
  朴素 restore 会把已消费的副作用一并复活，文献称 duplicated effect /
  resurrected authority）。为让 relay 臂可行，逆操作日志有界地放在状态里。
"""

from __future__ import annotations

from ..core.interfaces import Knobs, RuleSpec
from ..core.util import rng_for

WORLD = "world"


class LedgerSystem:
    domain = "ledger"
    autonomous = False
    # v2（2026-11-02）：判分时把同一到期时间的批次按原顺序合并（_pending_grade_canon）。
    # v1 要求分开写，模型把两批合并成一个 due@T[...] 时，条目和顺序都对也被判错。
    state_parser_version = "2"

    def __init__(self, accounts: list[str], init_bal: dict[str, int], rule: RuleSpec,
                 dynamics: dict | None = None):
        self.accounts = accounts  # 不含 world，字典序固定
        self.init_bal = init_bal
        self.rule = rule
        self.policy = rule.params.get("overdraft", "reject")
        self.fee = int(rule.params.get("fee", 25))
        self.hold_blocks = bool(rule.params.get("hold_blocks", True))
        dyn = dynamics or {}
        self.deferred = "defer" in dyn
        self.undoable = "undo" in dyn
        self.repeatable = "loop" in dyn
        self.max_undo = int((dyn.get("undo") or {}).get("max_undo_depth", 3))
        self.max_recent = int((dyn.get("loop") or {}).get("max_recent", 3))

    @property
    def dynamic(self) -> bool:
        return self.deferred or self.undoable or self.repeatable

    @property
    def headline_channel(self) -> str:
        """Dynamic state is graded exactly; its compact signature is only a screen.

        ``pending``/``log``/``recent`` are ordered, nested structures.  Counts and
        totals are useful cheap summaries, but no such summary can distinguish all
        semantically different states (for example, two pending transfers with the
        same amount and different destinations).  Claiming a state-exact horizon
        from that projection would therefore be unsound.
        """
        return "exact" if self.dynamic else "signature"

    def initial(self):
        st = {
            "bal": dict(self.init_bal),
            "hold": {a: 0 for a in [WORLD] + self.accounts},
            "fees": 0,
        }
        if self.dynamic:
            st["clock"] = 0
        if self.deferred:
            st["pending"] = []  # [[due_clock, [[src,dst,amt],...]], ...]
        if self.undoable:
            st["log"] = []  # 有界逆操作日志：[[{acct:delta,...}, fee_charged], ...]
        if self.repeatable:
            st["recent"] = []  # 有界近期指令表；repeat 按其中的编号引用（relay 臂也可行）
        return st

    @staticmethod
    def _pending_canon(pending):
        """Canonicalise semantically irrelevant ordering across due times.

        Settlement is ordered by due clock and Python's stable sort preserves
        insertion order among items due at the same clock.  Reordering items
        with *different* due clocks therefore cannot affect any future state;
        treating it as an exact-state error would grade presentation rather
        than execution.  Stable sorting by due time preserves the only order
        that can matter (ties) while quotienting out the irrelevant one.
        """
        return sorted(pending, key=lambda item: item[0])

    @classmethod
    def _pending_grade_canon(cls, pending):
        """判分用的规范形：按到期时间稳定排序后，把同一到期时间的批次按原顺序合并。

        结算时同一到期时间的批次按入队顺序依次执行，等价于把它们的各段按同样的顺序
        拼成一批，所以 `due@29[a,b]; due@29[c,d]` 与 `due@29[a,b,c,d]` 之后的每个状态都相同，
        只是写法不同。批次内与批次间的条目**顺序仍然保留**：交换任意两条仍判错。
        只用于判分（gradable / parse_state）；render 不变，生成闸门量的 token 数因此不受影响。
        """
        out: list = []
        for at, legs in cls._pending_canon(pending):
            legs = [list(x) for x in legs]
            if out and out[-1][0] == at:
                out[-1][1].extend(legs)
            else:
                out.append([at, legs])
        return out

    def gradable(self, s):
        st = {
            "bal": dict(s["bal"]),
            "hold": dict(s["hold"]),
            "fees": s["fees"],
        }
        for key in ("clock", "log", "recent"):
            if key in s:
                st[key] = s[key]
        if "pending" in s:
            st["pending"] = self._pending_grade_canon(s["pending"])
        return st

    # ---- 物理 ----
    def _avail(self, st, a):
        return st["bal"][a] - (st["hold"][a] if self.hold_blocks else 0)

    def _apply_legs(self, st, legs, delta: dict[str, int]) -> int:
        """按顺序执行分腿，累计到 delta；返回本次产生的手续费。"""
        fee_total = 0
        for src, dst, amt in legs:
            if self._avail(st, src) >= amt:
                st["bal"][src] -= amt
                st["bal"][dst] += amt
                delta[src] = delta.get(src, 0) - amt
                delta[dst] = delta.get(dst, 0) + amt
            elif self.policy == "fee":
                # 本金部分可回退，手续费部分**已固化**：不进 delta，undo 时不退还。
                # （若把手续费也放进 delta，undo 会凭空造出一份钱，守恒律立刻报错——
                #  闸门 g 正是这样抓到第一版实现的语义错误的。）
                st["bal"][src] -= amt + self.fee
                st["bal"][dst] += amt
                st["fees"] += self.fee
                delta[src] = delta.get(src, 0) - amt
                delta[dst] = delta.get(dst, 0) + amt
                fee_total += self.fee
            # policy == "reject"：该腿完全不发生，后续腿继续尝试
        return fee_total

    def _push_log(self, st, delta: dict[str, int], fee: int) -> None:
        if not self.undoable or (not delta and not fee):
            return
        st["log"] = (st["log"] + [[delta, fee]])[-self.max_undo :]

    def step(self, s, a):
        st = {
            "bal": dict(s["bal"]),
            "hold": dict(s["hold"]),
            "fees": s["fees"],
        }
        for k in ("clock", "pending", "log", "recent"):
            if k in s:
                st[k] = s[k] if k == "clock" else [x for x in s[k]]
        if "clock" in st:
            st["clock"] = s["clock"] + 1

        # 1) 先结算到期的延迟项（按到期时间、再按入队顺序）
        if self.deferred:
            due = [p for p in st["pending"] if p[0] <= st["clock"]]
            st["pending"] = [p for p in st["pending"] if p[0] > st["clock"]]
            for _at, legs in sorted(due, key=lambda p: p[0]):
                d: dict[str, int] = {}
                fee = self._apply_legs(st, legs, d)
                self._push_log(st, d, fee)

        # 2) 再执行本步动作
        op = a["op"]
        if op == "transfer":
            d = {}
            fee = self._apply_legs(st, a["legs"], d)
            self._push_log(st, d, fee)
        elif op == "schedule":
            st["pending"] = st["pending"] + [[st["clock"] + int(a["delay"]), a["legs"]]]
        elif op == "undo":
            k = min(int(a["k"]), len(st.get("log", [])))
            for _ in range(k):
                delta, _fee = st["log"].pop()
                for acct, dv in delta.items():
                    st["bal"][acct] -= dv  # 余额回滚
                # 手续费**不退**：已固化的副作用不参与回退
        elif op == "repeat":
            # 循环：把 recent 里编号为 idx 的指令依次再执行 n 轮
            for _round in range(int(a["n"])):
                for i in a["idx"]:
                    inner = st["recent"][i - 1] if 1 <= i <= len(st["recent"]) else None
                    if inner is None:
                        continue
                    d = {}
                    fee = self._apply_legs(st, inner["legs"], d)
                    self._push_log(st, d, fee)
        elif op == "hold":
            amt = min(a["amt"], max(0, st["bal"][a["acct"]] - st["hold"][a["acct"]]))
            st["hold"][a["acct"]] += amt
        elif op == "release":
            st["hold"][a["acct"]] -= min(a["amt"], st["hold"][a["acct"]])
        else:  # pragma: no cover
            raise ValueError(op)
        if self.repeatable and op == "transfer":  # 只有普通转账进 recent，避免 repeat 递归
            st["recent"] = (st["recent"] + [{"legs": a["legs"]}])[-self.max_recent :]
        return st

    def step_alt(self, s, a):
        """第二实现：undo 走**补偿交易**路径（把逆操作表达成强制转账），
        延迟结算走"先算净 delta 再一次性应用"，与主实现的原地修改是不同路径。"""
        st = {"bal": dict(s["bal"]), "hold": dict(s["hold"]), "fees": s["fees"]}
        for k in ("clock", "pending", "log", "recent"):
            if k in s:
                st[k] = s[k] if k == "clock" else [x for x in s[k]]
        if "clock" in st:
            st["clock"] = s["clock"] + 1

        def run_legs(legs):
            d: dict[str, int] = {}
            fee = 0
            for src, dst, amt in legs:
                cur = st["bal"][src]
                held = st["hold"][src] if self.hold_blocks else 0
                if cur - held >= amt:
                    st["bal"][src] = cur - amt
                    st["bal"][dst] += amt
                    d[src] = d.get(src, 0) - amt
                    d[dst] = d.get(dst, 0) + amt
                elif self.policy == "fee":
                    st["bal"][src] = cur - amt - self.fee
                    st["bal"][dst] += amt
                    st["fees"] += self.fee
                    d[src] = d.get(src, 0) - amt   # 只有本金可回退
                    d[dst] = d.get(dst, 0) + amt
                    fee += self.fee
            if self.undoable and (d or fee):
                st["log"] = (st["log"] + [[d, fee]])[-self.max_undo :]

        if self.deferred:
            keep, fire = [], []
            for p in st["pending"]:
                (fire if p[0] <= st["clock"] else keep).append(p)
            st["pending"] = keep
            for _at, legs in sorted(fire, key=lambda p: p[0]):
                run_legs(legs)

        op = a["op"]
        if op == "transfer":
            run_legs(a["legs"])
        elif op == "schedule":
            st["pending"] = st["pending"] + [[st["clock"] + int(a["delay"]), a["legs"]]]
        elif op == "undo":
            k = min(int(a["k"]), len(st.get("log", [])))
            for _ in range(k):
                delta, _fee = st["log"].pop()
                # 补偿：把每笔正向变动表达成一条反向"强制转账"（不校验可用余额）
                for acct, dv in sorted(delta.items()):
                    st["bal"][acct] += -dv
        elif op == "repeat":
            replay = []
            for _round in range(int(a["n"])):
                for i in a["idx"]:
                    if 1 <= i <= len(st["recent"]):
                        replay.append(st["recent"][i - 1]["legs"])
            # A repeated *instruction* is one reversible transaction, regardless
            # of its number of legs.  The old alternative implementation called
            # run_legs once per leg, producing a different undo log even though
            # balances happened to agree.  Materialise the replay plan first
            # (different control path from step()), while preserving transaction
            # boundaries required by the public rule text.
            for legs in replay:
                run_legs(legs)
        elif op == "hold":
            room = max(0, st["bal"][a["acct"]] - st["hold"][a["acct"]])
            st["hold"][a["acct"]] += min(a["amt"], room)
        elif op == "release":
            st["hold"][a["acct"]] -= min(a["amt"], st["hold"][a["acct"]])
        if self.repeatable and op == "transfer":
            st["recent"] = (st["recent"] + [{"legs": a["legs"]}])[-self.max_recent :]
        return st

    # ---- 文本 ----
    def rules_prompt(self):
        pol = (
            "if the available balance is insufficient, that leg **does not happen** (it is skipped "
            "entirely) and the remaining legs are still attempted"
            if self.policy == "reject"
            else f"if the available balance is insufficient the transfer still happens, but an extra "
                 f"fee of {self.fee} is deducted from the sender and added to fees"
        )
        hb = (
            "held funds cannot be spent (available balance = balance - hold)"
            if self.hold_blocks else "held funds do not affect the available balance"
        )
        cf = (
            "\nNote: these are not the usual banking semantics. Follow the rules stated here exactly."
            if self.rule.counterfactual else ""
        )
        extra = ""
        if self.deferred:
            extra += (
                "\n- **Deferred effects**: the legs of a `schedule d` instruction are not executed "
                "immediately. If the displayed input state has `clock=c`, processing the next action "
                "first advances the clock to `c+1`; due items settle; and a `schedule d` action is "
                "then enqueued with **due=(c+1)+d**. Example: from clock=0, `schedule 12` produces "
                "clock=1 and `due@13`; it settles at the beginning of step/clock 13 before that "
                "step's action. Every step first settles all items that have come due, and only then "
                "executes the instruction for that step. The `pending` field lists all unsettled items."
            )
        if self.repeatable:
            extra += (
                f"\n- **Loop**: `repeat idx n` re-executes the instructions at indices `idx` in the "
                f"`recent` table, in the given order, for n rounds (rounds also run in order). "
                f"`recent` holds at most the last {self.max_recent} plain transfer instructions; "
                f"index 1 is the oldest."
            )
        if self.undoable:
            extra += (
                f"\n- **Rollback**: `undo k` reverses the most recent k **transactions**, "
                f"last-in-first-out. **One transfer instruction counts as one transaction** no matter "
                f"how many legs it has, and each batch of deferred settlements likewise counts as one; "
                f"reversing a transaction reverses all of its legs together. "
                f"**Only the principal is returned** — any fee already charged is not refunded (fees "
                f"stays unchanged and the sender does not get that fee back). The `log` field lists the "
                f"net balance changes of at most the last {self.max_undo} reversible transactions; "
                f"a reversed transaction is removed from the log."
            )
        fmt = ""
        if self.dynamic:
            fmt += "\nState-format grammar (preserve this exact structure):"
        if self.deferred:
            fmt += (
                "\n- pending=(empty), or pending=due@T[src->dst:amount,...]; "
                "due@T[...] (items are shown in increasing due-time order)."
            )
        if self.repeatable:
            fmt += (
                "\n- recent=(empty), or recent=[1]src->dst:amount,...; "
                "[2]src->dst:amount,... ."
            )
        if self.undoable:
            fmt += (
                "\n- log=(empty), or log={account:+delta,...|fee=N}; "
                "{account:+delta,...|fee=N}."
            )
        return (
            "This is a ledger. Each account has a **balance** (bal) and a **hold** amount, and there "
            "is a global **fees** counter.\n"
            f"- {hb};\n"
            "- a transfer instruction has one or more legs, executed **in the order given**, with "
            "each leg seeing the result of the previous one;\n"
            f"- {pol};\n"
            "- a hold instruction freezes the given amount, but at most the currently unheld part;\n"
            "- a release instruction unfreezes the given amount, down to 0 at most.\n"
            f"- the account {WORLD} represents the outside world and obeys the same rules."
            f"{extra}{fmt}{cf}"
        )

    def render(self, s, notation="default"):
        rows = [f"{a}: bal={s['bal'][a]} hold={s['hold'][a]}" for a in [WORLD] + self.accounts]
        out = "\n".join(rows) + f"\nfees={s['fees']}"
        if "clock" in s:
            out += f"\nclock={s['clock']}"
        if self.deferred:
            if s["pending"]:
                items = "; ".join(
                    f"due@{at}[" + ",".join(f"{x}->{y}:{z}" for x, y, z in legs) + "]"
                    for at, legs in self._pending_canon(s["pending"])
                )
            else:
                items = "(empty)"
            out += f"\npending={items}"
        if self.repeatable:
            if s["recent"]:
                items = "; ".join(
                    f"[{i+1}]" + ",".join(f"{x}->{y}:{z}" for x, y, z in r["legs"])
                    for i, r in enumerate(s["recent"])
                )
            else:
                items = "(empty)"
            out += f"\nrecent={items}"
        if self.undoable:
            if s["log"]:
                items = "; ".join(
                    "{" + ",".join(f"{k}:{v:+d}" for k, v in sorted(d.items())) + f"|fee={f}}}"
                    for d, f in s["log"]
                )
            else:
                items = "(empty)"
            out += f"\nlog={items}"
        return out

    def render_action(self, a):
        if a["op"] == "transfer":
            legs = "; ".join(f"{src} -> {dst} amount {amt}" for src, dst, amt in a["legs"])
            return f"transfer: {legs}"
        if a["op"] == "schedule":
            legs = "; ".join(f"{src} -> {dst} amount {amt}" for src, dst, amt in a["legs"])
            return (
                f"schedule {a['delay']} (after clock advances to c+1, enqueue at "
                f"due=(c+1)+{a['delay']}): {legs}"
            )
        if a["op"] == "undo":
            return f"undo {a['k']} (reverse the last {a['k']} transactions; fees are not refunded)"
        if a["op"] == "repeat":
            idx = ",".join(str(i) for i in a["idx"])
            return f"repeat [{idx}] x {a['n']} (re-run these recent instructions for {a['n']} rounds)"
        if a["op"] == "hold":
            return f"hold: freeze {a['amt']} on {a['acct']}"
        return f"release: unfreeze {a['amt']} on {a['acct']}"

    def parse_state(self, text, notation="default"):
        import re

        bal, hold = {}, {}
        fees = clock = None
        pending, log, recent = [], [], []
        for ln in text.strip().splitlines():
            t = ln.strip()
            m = re.match(r"([A-Za-z_][\w]*)\s*:\s*bal\s*=\s*(-?\d+)\s+hold\s*=\s*(-?\d+)", t)
            if m:
                bal[m.group(1)] = int(m.group(2))
                hold[m.group(1)] = int(m.group(3))
                continue
            m = re.match(r"fees\s*=\s*(-?\d+)", t)
            if m:
                fees = int(m.group(1))
                continue
            m = re.match(r"clock\s*=\s*(-?\d+)", t)
            if m:
                clock = int(m.group(1))
                continue
            if t.startswith("pending="):
                body = t.split("=", 1)[1].strip()
                if body not in ("(empty)", ""):
                    for item in body.split(";"):
                        mi = re.search(r"due@(-?\d+)\s*\[(.*?)\]", item)
                        if not mi:
                            return None
                        legs = []
                        for leg in mi.group(2).split(","):
                            ml = re.match(r"\s*(\w+)->(\w+):(-?\d+)\s*$", leg)
                            if not ml:
                                return None
                            legs.append([ml.group(1), ml.group(2), int(ml.group(3))])
                        pending.append([int(mi.group(1)), legs])
                continue
            if t.startswith("log="):
                body = t.split("=", 1)[1].strip()
                if body not in ("(empty)", ""):
                    for item in body.split(";"):
                        mi = re.search(r"\{(.*?)\|fee=(-?\d+)\}", item)
                        if not mi:
                            return None
                        delta = {}
                        inner = mi.group(1).strip()
                        if inner:
                            for kv in inner.split(","):
                                mk = re.match(r"\s*(\w+)\s*:\s*([+-]?\d+)\s*$", kv)
                                if not mk:
                                    return None
                                delta[mk.group(1)] = int(mk.group(2))
                        log.append([delta, int(mi.group(2))])
                continue
            if t.startswith("recent="):
                body = t.split("=", 1)[1].strip()
                if body not in ("(empty)", ""):
                    for item in body.split(";"):
                        legs = []
                        for leg in re.findall(r"(\w+)->(\w+):(-?\d+)", item):
                            legs.append([leg[0], leg[1], int(leg[2])])
                        if not legs:
                            return None
                        recent.append({"legs": legs})
                continue
        order = [WORLD] + self.accounts
        if fees is None or sorted(bal) != sorted(order) or sorted(hold) != sorted(order):
            return None
        st = {"bal": bal, "hold": hold, "fees": fees}
        if self.dynamic:
            if clock is None:
                return None
            st["clock"] = clock
        if self.deferred:
            st["pending"] = self._pending_grade_canon(pending)
        if self.undoable:
            st["log"] = log
        if self.repeatable:
            st["recent"] = recent
        return st

    # ---- 三档通道 ----
    def signature(self, s):
        order = [WORLD] + self.accounts
        sig = [s["bal"][a] for a in order] + [s["hold"][a] for a in order] + [s["fees"]]
        # 在飞状态必须进签名，否则 pending/log 加了也测不到
        if self.deferred:
            sig += [len(s["pending"]), sum(z for _at, legs in s["pending"] for _x, _y, z in legs)]
        if self.undoable:
            sig += [len(s["log"])]
        if self.repeatable:
            sig += [len(s["recent"])]
        return sig

    def signature_prompt(self):
        order = [WORLD] + self.accounts
        base = (
            f"first the balances of the {len(order)} accounts in order ({' '.join(order)}), then the "
            f"{len(order)} hold amounts in the same order, then fees"
        )
        tail, n = "", 2 * len(order) + 1
        if self.deferred:
            tail += ", then the number of pending items and their total unsettled amount"
            n += 2
        if self.undoable:
            tail += ", then the number of entries in log"
            n += 1
        if self.repeatable:
            tail += ", then the number of entries in recent"
            n += 1
        return base + tail + f"; {n} integers separated by spaces"

    def probe(self, s, rng):
        kinds = ["bal", "avail", "fees"] + (["pending"] if self.deferred else []) + (
            ["log"] if self.undoable else []
        )
        kind = rng.choice(kinds)
        acct = rng.choice([WORLD] + self.accounts)
        if kind == "bal":
            return f"What is the balance of account {acct}? Answer with a single integer.", str(s["bal"][acct])
        if kind == "avail":
            return (
                f"What is the available balance of account {acct}? Answer with a single integer.",
                str(self._avail(s, acct)),
            )
        if kind == "pending":
            return (
                "How many deferred transactions are still unsettled? Answer with a single integer.",
                str(len(s["pending"])),
            )
        if kind == "log":
            return (
                "How many transactions can currently be reversed? Answer with a single integer.",
                str(len(s["log"])),
            )
        return "What is the cumulative fees total? Answer with a single integer.", str(s["fees"])

    def affordances(self, s):
        out = []
        for src in [WORLD] + self.accounts:
            for dst in [WORLD] + self.accounts:
                if src != dst:
                    out.append({"op": "transfer", "legs": [[src, dst, 100]]})
        return out

    def invariants(self, s):
        total = sum(s["bal"].values()) + s["fees"]
        assert total == self._total, f"守恒破坏：{total} != {self._total}"
        assert all(v >= 0 for v in s["hold"].values()), "冻结额不可为负"
        if self.undoable:
            assert len(s["log"]) <= self.max_undo, "逆操作日志超过上限"

    def changed_fields(self, a, b):
        n = sum(1 for k in a["bal"] if a["bal"][k] != b["bal"][k])
        n += sum(1 for k in a["hold"] if a["hold"][k] != b["hold"][k])
        n += 1 if a["fees"] != b["fees"] else 0
        if self.deferred:
            n += 1 if a["pending"] != b["pending"] else 0
        if self.undoable:
            n += 1 if a["log"] != b["log"] else 0
        if self.repeatable:
            n += 1 if a["recent"] != b["recent"] else 0
        return n

    def n_fields(self, s):
        return 2 * len(s["bal"]) + 1


class Generator:
    domain = "ledger"
    version = "4.0.0"  # 机制键改名（repeat->loop）改变 knobs ⇒ instance_id 变化
    default_rule = RuleSpec("reject", {"overdraft": "reject", "fee": 25, "hold_blocks": True})
    counterfactual_rule = RuleSpec(
        "fee_no_hold",
        {"overdraft": "fee", "fee": 25, "hold_blocks": False},
        counterfactual=True,
    )

    def build(self, seed, knobs: Knobs, rule: RuleSpec):
        n = int(knobs.extra.get("n_accounts", 5))
        names = [chr(ord("A") + i) for i in range(n)]
        rng = rng_for(seed, "ledger_init")
        bal = {a: rng.randrange(200, 900) for a in names}
        bal[WORLD] = 5000
        from ..core.mechanisms import resolve

        dyn = resolve("ledger", knobs.extra, seed)
        sysm = LedgerSystem(names, bal, rule, dyn)
        sysm._total = sum(bal.values())
        return sysm

    def actions(self, system: LedgerSystem, seed, knobs: Knobs):
        rng = rng_for(seed, "ledger_acts")
        names = [WORLD] + system.accounts
        from ..core.mechanisms import resolve

        dyn = resolve("ledger", knobs.extra, seed)
        p_def = float((dyn.get("defer") or {}).get("rate", 0.45)) if "defer" in dyn else 0.0
        p_undo = float((dyn.get("undo") or {}).get("rate", 0.35)) if "undo" in dyn else 0.0
        p_rep = float((dyn.get("loop") or {}).get("rate", 0.3)) if "loop" in dyn else 0.0
        max_delay = int((dyn.get("defer") or {}).get("max_delay", 3))
        fixed_delay = (dyn.get("defer") or {}).get("fixed_delay")
        force_schedule = bool((dyn.get("defer") or {}).get("force_schedule", False))
        acts = []
        st = system.initial()
        for _ in range(knobs.steps_max):
            a = None
            for _try in range(40):
                roll = rng.random()
                legs = []
                for _ in range(max(1, knobs.chain_depth)):
                    src, dst = rng.sample(names, 2)
                    legs.append([src, dst, rng.randrange(50, 500)])
                if force_schedule:
                    cand = {
                        "op": "schedule",
                        "delay": int(fixed_delay if fixed_delay is not None else max_delay),
                        "legs": legs,
                    }
                elif system.repeatable and roll < p_rep and st.get("recent"):
                    n_ref = rng.randrange(1, min(2, len(st["recent"])) + 1)
                    cand = {
                        "op": "repeat",
                        "idx": sorted(rng.sample(range(1, len(st["recent"]) + 1), n_ref)),
                        "n": rng.randrange(1, 3),
                    }
                elif system.undoable and p_rep <= roll < p_rep + p_undo and st.get("log"):
                    cand = {"op": "undo", "k": rng.randrange(1, len(st["log"]) + 1)}
                elif system.deferred and p_rep + p_undo <= roll < p_rep + p_undo + p_def:
                    delay = int(fixed_delay) if fixed_delay is not None else rng.randrange(1, max_delay + 1)
                    cand = {"op": "schedule", "delay": delay, "legs": legs}
                elif roll < p_rep + p_undo + p_def + 0.75 * max(0.0, 1 - p_rep - p_undo - p_def):
                    cand = {"op": "transfer", "legs": legs}
                elif roll < p_rep + p_undo + p_def + 0.9 * max(0.0, 1 - p_rep - p_undo - p_def):
                    cand = {"op": "hold", "acct": rng.choice(system.accounts), "amt": rng.randrange(50, 300)}
                else:
                    cand = {"op": "release", "acct": rng.choice(system.accounts), "amt": rng.randrange(50, 300)}
                if system.changed_fields(st, system.step(st, cand)) > 0:
                    a = cand
                    break
            if a is None:  # 极少数情况下所有候选都是 no-op
                a = {"op": "transfer", "legs": [[WORLD, system.accounts[0], 100]]}
            acts.append(a)
            st = system.step(st, a)
        return acts


GEN = Generator()
