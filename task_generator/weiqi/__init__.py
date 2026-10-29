"""围棋：稀疏变更对照域（每步仅变 1–2 点位 ⇒ 判别力最低、最易被抄写刷）。

因此判分必须靠提子/气事件加权，且主力用 9x9 均匀随机合法着法 split（完全生成式、
零污染、提子分布可控）。真实棋谱 split 需 corpora/ 语料与许可确认，见 spec §8.1。
"""

from __future__ import annotations

from ..core.interfaces import Knobs, RuleSpec
from ..core.util import rng_for


class GoSystem:
    domain = "weiqi"
    autonomous = False
    # Parser acceptance is evaluator behavior, not task physics.  Keep it
    # explicitly versioned so result config fingerprints can distinguish the
    # original strict ``ko: r,c`` contract from the compatible v2 spelling.
    state_parser_version = "2"

    def __init__(self, n: int, rule: RuleSpec):
        self.n, self.rule = n, rule
        self.ko_rule = bool(rule.params.get("simple_ko", True))
        self.suicide_ok = bool(rule.params.get("allow_suicide", False))

    def initial(self):
        return {
            "b": [[0] * self.n for _ in range(self.n)],
            "turn": 1,
            "ko": None,
            "cap": [0, 0],
        }

    # ---- 群与气 ----
    def _nbs(self, r, c):
        for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= rr < self.n and 0 <= cc < self.n:
                yield rr, cc

    def _group(self, b, r, c):
        col = b[r][c]
        stack, seen, libs = [(r, c)], {(r, c)}, set()
        while stack:
            x, y = stack.pop()
            for xx, yy in self._nbs(x, y):
                v = b[xx][yy]
                if v == 0:
                    libs.add((xx, yy))
                elif v == col and (xx, yy) not in seen:
                    seen.add((xx, yy))
                    stack.append((xx, yy))
        return seen, libs

    def step(self, s, a):
        if "moves" in a:  # 多手一步
            cur = s
            for mv in a["moves"]:
                cur = self.step(cur, {"r": mv[0], "c": mv[1]})
            return self.env_event(cur, a)
        b = [row[:] for row in s["b"]]
        p, cap = s["turn"], list(s["cap"])
        if a.get("pass"):
            return self.env_event({"b": b, "turn": 3 - p, "ko": None, "cap": cap}, a)
        r, c = a["r"], a["c"]
        if b[r][c] != 0 or (self.ko_rule and s["ko"] == [r, c]):
            return self.env_event({"b": b, "turn": 3 - p, "ko": None, "cap": cap}, a)
        b[r][c] = p
        taken = []
        for rr, cc in self._nbs(r, c):
            if b[rr][cc] == 3 - p:
                grp, libs = self._group(b, rr, cc)
                if not libs:
                    taken += list(grp)
        for x, y in set(taken):
            b[x][y] = 0
        cap[p - 1] += len(set(taken))
        grp, libs = self._group(b, r, c)
        if not libs and not self.suicide_ok:  # 禁自杀：整步作废
            return self.env_event({"b": [row[:] for row in s["b"]], "turn": 3 - p, "ko": None, "cap": list(s["cap"])}, a)
        ko = None
        if self.ko_rule and len(set(taken)) == 1 and len(grp) == 1 and len(libs) == 1:
            ko = list(set(taken)[0]) if False else list(next(iter(set(taken))))
        return self.env_event({"b": b, "turn": 3 - p, "ko": ko, "cap": cap}, a)

    def env_event(self, s, a):
        """环境事件（机制 `event`）：**状态改变不来自模型的动作**。

        本域的自然语义是「环境多走一手」：先完成模型这一步自身的转移，再由环境按预告的
        坐标走一手。内部调用 `step` 时传的动作**不带 `env`**，所以递归深度恒为 1。
        """
        ev = (a or {}).get("env") if isinstance(a, dict) else None
        if not ev:
            return s
        return self.step(s, {"r": int(ev["r"]), "c": int(ev["c"])})

    def step_alt(self, s, a):
        """第二实现：落子后对**全盘**重扫所有群（而非只看邻接群）来判定提子。"""
        if "moves" in a:
            cur = s
            for mv in a["moves"]:
                cur = self.step_alt(cur, {"r": mv[0], "c": mv[1]})
            return self.env_event(cur, a)
        b = [row[:] for row in s["b"]]
        p, cap = s["turn"], list(s["cap"])
        if a.get("pass"):
            return self.env_event({"b": b, "turn": 3 - p, "ko": None, "cap": cap}, a)
        r, c = a["r"], a["c"]
        if b[r][c] != 0 or (self.ko_rule and s["ko"] == [r, c]):
            return self.env_event({"b": b, "turn": 3 - p, "ko": None, "cap": cap}, a)
        b[r][c] = p
        dead: set[tuple[int, int]] = set()
        done: set[tuple[int, int]] = set()
        for x in range(self.n):
            for y in range(self.n):
                if b[x][y] == 3 - p and (x, y) not in done:
                    grp, libs = self._group(b, x, y)
                    done |= grp
                    if not libs:
                        dead |= grp
        for x, y in dead:
            b[x][y] = 0
        cap[p - 1] += len(dead)
        grp, libs = self._group(b, r, c)
        if not libs and not self.suicide_ok:
            return self.env_event({"b": [row[:] for row in s["b"]], "turn": 3 - p, "ko": None, "cap": list(s["cap"])}, a)
        ko = list(next(iter(dead))) if (self.ko_rule and len(dead) == 1 and len(grp) == 1 and len(libs) == 1) else None
        return self.env_event({"b": b, "turn": 3 - p, "ko": ko, "cap": cap}, a)

    # ---- 文本 ----
    def rules_prompt(self):
        ko = "immediate recapture is forbidden (simple ko)" if self.ko_rule else "there is no ko rule"
        su = (
            "suicide is allowed" if self.suicide_ok else
            "suicide is forbidden: if your own group would have no liberties after the move, the "
            "move is void and only the turn changes"
        )
        cf = "\nNote: these rules differ from standard Go." if self.rule.counterfactual else ""
        return (
            f"This is {self.n}x{self.n} Go. X = black, O = white, . = empty.\n"
            "Rules: after a stone is placed, first remove every opponent group that has **no "
            "liberties** (a group is a set of same-colour stones connected orthogonally; a liberty "
            f"is an adjacent empty point), then evaluate your own group; {su}; {ko}. Playing on a "
            f"non-empty point or on the ko point makes the move void and only changes the turn.\n"
            "The state also reports `ko`, the single point (row,column) that may not be played on "
            "the next move, or `none`.{cf}"
        )

    def render(self, s, notation="default"):
        ch = {0: ".", 1: "X", 2: "O"}
        body = "\n".join("".join(ch[v] for v in row) for row in s["b"])
        ko = "none" if s["ko"] is None else f"{s['ko'][0]+1},{s['ko'][1]+1}"
        return (
            f"{body}\nto move: {'black (X)' if s['turn']==1 else 'white (O)'}"
            f"  captures: black={s['cap'][0]} white={s['cap'][1]}  ko: {ko}"
        )

    def render_action(self, a):
        """动作文本。带 `env` 时**必须预告环境这一手**——announced 变体的定义就是模型
        有信息可用；不预告就变成了猜，测的不再是执行而是运气。"""
        text = self._render_action_base(a)
        ev = (a or {}).get("env") if isinstance(a, dict) else None
        if not ev:
            return text
        return text + " " + "Then the environment itself plays at row {r}, column {c} for whoever is to move at that point (apply the move above first, the environment move second).".format(r=int(ev["r"]) + 1, c=int(ev["c"]) + 1)

    def _render_action_base(self, a):
        if "moves" in a:
            return "Play these moves in order: " + "; ".join(
                f"row {r+1}, column {c+1} (by whoever is to move at that point)" for r, c in a["moves"]
            ) + "."
        if a.get("pass"):
            return "The player to move passes."
        return f"The player to move plays at row {a['r']+1}, column {a['c']+1}."

    def parse_state(self, text, notation="default"):
        import re

        ch = {".": 0, "X": 1, "O": 2}
        rows, turn, cap, ko = [], None, None, "missing"
        for ln in text.strip().splitlines():
            t = ln.strip()
            if t and set(t) <= set(".XO"):
                rows.append([ch[c] for c in t])
                continue
            low = t.lower()
            if "to move" in low:
                # 必须只看 "to move:" 那一段——整行里还有 "captures: black=0"，
                # 用 `"black" in low` 会把行棋方永远判成黑（往返自检抓到的）
                mt = re.search(r"to move\s*:\s*(black|white|game over|\(x\)|\(o\))", low)
                turn = None
                if mt:
                    tok = mt.group(1)
                    turn = 1 if tok in ("black", "(x)") else (2 if tok in ("white", "(o)") else 0)
                m = re.search(r"black\s*=\s*(-?\d+)\s+white\s*=\s*(-?\d+)", low)
                if m:
                    cap = [int(m.group(1)), int(m.group(2))]
                # V2 accepts the two unambiguous spellings models commonly
                # emit.  Parentheses must be balanced; incomplete variants
                # remain parse failures rather than being guessed.
                mk = re.search(
                    r"ko\s*:\s*(?:"
                    r"(none)|"
                    r"\(\s*(\d+)\s*,\s*(\d+)\s*\)|"
                    r"(\d+)\s*,\s*(\d+)"
                    r")\s*$",
                    low,
                )
                if mk:
                    if mk.group(1) == "none":
                        ko = None
                    else:
                        row = mk.group(2) or mk.group(4)
                        col = mk.group(3) or mk.group(5)
                        ko = [int(row) - 1, int(col) - 1]
        if len(rows) != self.n or any(len(r) != self.n for r in rows):
            return None
        if turn is None or cap is None or ko == "missing":
            return None
        return {"b": rows, "turn": turn, "ko": ko, "cap": cap}

    # ---- 三档通道（稀疏变更 ⇒ 签名必须含提子事件）----
    def signature(self, s):
        b = s["b"]
        rb = [sum(1 for v in row if v == 1) for row in b]
        rw = [sum(1 for v in row if v == 2) for row in b]
        cb = [sum(1 for r in range(self.n) if b[r][c] == 1) for c in range(self.n)]
        cw = [sum(1 for r in range(self.n) if b[r][c] == 2) for c in range(self.n)]
        return rb + rw + cb + cw + list(s["cap"]) + [s["turn"]]

    def signature_prompt(self):
        return (
            f"the number of black stones in each row ({self.n} integers), then white stones per row "
            f"({self.n}), then black stones per column ({self.n}), then white stones per column "
            f"({self.n}), then the cumulative capture counts (captured by black, then by white), "
            f"then who is to move (1 = black, 2 = white); {4*self.n+3} integers separated by spaces"
        )

    def probe(self, s, rng):
        kind = rng.choice(["cell", "cap", "libs"])
        if kind == "cell":
            r, c = rng.randrange(self.n), rng.randrange(self.n)
            return (
                f"What is at row {r+1}, column {c+1}? Answer X, O or . (empty) only.",
                {0: ".", 1: "X", 2: "O"}[s["b"][r][c]],
            )
        if kind == "cap":
            i = rng.choice([0, 1])
            who = "black" if i == 0 else "white"
            return (
                f"How many stones has {who} captured in total? Answer with a single integer.",
                str(s["cap"][i]),
            )
        occ = [(r, c) for r in range(self.n) for c in range(self.n) if s["b"][r][c]]
        if not occ:
            return "How many stones are on the board? Answer with a single integer.", "0"
        r, c = rng.choice(occ)
        _, libs = self._group(s["b"], r, c)
        return (
            f"How many liberties does the group at row {r+1}, column {c+1} have? "
            "Answer with a single integer.",
            str(len(libs)),
        )

    def affordances(self, s):
        out = []
        for r in range(self.n):
            for c in range(self.n):
                if s["b"][r][c] != 0:
                    continue
                if self.ko_rule and s["ko"] == [r, c]:
                    continue
                nxt = self.step(s, {"r": r, "c": c})
                if nxt["b"] != s["b"]:  # 作废手不算合法
                    out.append({"r": r, "c": c})
        return out

    def invariants(self, s):
        for r in range(self.n):
            for c in range(self.n):
                if s["b"][r][c]:
                    _, libs = self._group(s["b"], r, c)
                    assert libs, f"({r},{c}) 处存在无气连通块"

    def changed_fields(self, a, b):
        n = sum(1 for r in range(self.n) for c in range(self.n) if a["b"][r][c] != b["b"][r][c])
        return n + (1 if a["cap"] != b["cap"] else 0) + (1 if a["turn"] != b["turn"] else 0)

    def n_fields(self, s):
        return self.n * self.n + 3


class Generator:
    domain = "weiqi"
    version = "2.0.0"
    default_rule = RuleSpec("go_simple_ko", {"simple_ko": True, "allow_suicide": False})
    counterfactual_rule = RuleSpec(
        "go_suicide_ok", {"simple_ko": False, "allow_suicide": True}, counterfactual=True
    )

    def build(self, seed, knobs: Knobs, rule: RuleSpec):
        return GoSystem(int(knobs.extra.get("n", 9)), rule)

    def actions(self, system: GoSystem, seed, knobs: Knobs):
        rng = rng_for(seed, "go_acts")
        st = system.initial()
        acts = []
        from ..core.mechanisms import resolve

        _dyn = resolve("weiqi", knobs.extra, seed)
        _ev_rate = float((_dyn.get("event") or {}).get("rate", 0.0)) if "event" in _dyn else 0.0
        _ev_rng = rng_for(seed, "weiqi_events")
        prefer_cap = bool(knobs.extra.get("prefer_captures", True))
        plies = max(1, int(knobs.extra.get("plies_per_step", 1)))
        for _ in range(knobs.steps_max):
            moves, cur = [], st
            for _ply in range(plies):
                cand = system.affordances(cur)
                if not cand:
                    raise ValueError("无合法着法：轨迹过短")
                if prefer_cap:
                    caps = [a for a in cand if system.step(cur, a)["cap"] != cur["cap"]]
                    if caps and rng.random() < 0.5:
                        cand = caps
                mv = rng.choice(cand)
                moves.append([mv["r"], mv["c"]])
                cur = system.step(cur, mv)
            a = {"moves": moves} if plies > 1 else {"r": moves[0][0], "c": moves[0][1]}
            # 机制 `event`：按预告的概率，让环境在本步之后自己走一手。
            # 环境这一手必须从**执行完模型动作之后**的合法着法里选，否则它可能是 no-op，
            # 那就成了「宣布了一件不会发生的事」，比不宣布更坏。
            if _ev_rate:
                _nxt = system.step(st, a)
                if _ev_rng.random() < _ev_rate:
                    # 只从**真的会改变状态**的着法里选。mines 的 affordances 含雷格，
                    # 点雷是 no-op；预告了却不改状态比不预告更坏——模型会照着预告改，反而错。
                    _cand = [
                        x for x in system.affordances(_nxt)
                        if system.changed_fields(_nxt, system.step(_nxt, x)) > 0
                    ]
                    if _cand:
                        _pick = _cand[_ev_rng.randrange(len(_cand))]
                        a = {**a, "env": {"r": int(_pick["r"]), "c": int(_pick["c"])}}
            acts.append(a)
            st = system.step(st, a)
        return acts


GEN = Generator()
