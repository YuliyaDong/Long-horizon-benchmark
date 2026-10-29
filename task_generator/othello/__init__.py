"""黑白棋：后果隐含度满分——落子只给坐标，翻转全靠八方向射线演算。"""

from __future__ import annotations

from ..core.interfaces import Knobs, RuleSpec
from ..core.util import rng_for

DIRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
NAMES = {1: "black (X)", 2: "white (O)"}


class OthelloSystem:
    domain = "othello"
    autonomous = False

    def __init__(self, n: int, rule: RuleSpec):
        self.n, self.rule = n, rule
        self.dirs = DIRS if rule.params.get("diagonals", True) else [d for d in DIRS if 0 in d]

    def initial(self):
        n = self.n
        b = [[0] * n for _ in range(n)]
        h = n // 2
        b[h - 1][h - 1], b[h][h] = 2, 2
        b[h - 1][h], b[h][h - 1] = 1, 1
        return {"b": b, "turn": 1}

    def _flips(self, b, r, c, p):
        if b[r][c] != 0:
            return []
        out = []
        for dr, dc in self.dirs:
            line, rr, cc = [], r + dr, c + dc
            while 0 <= rr < self.n and 0 <= cc < self.n and b[rr][cc] == 3 - p:
                line.append((rr, cc))
                rr, cc = rr + dr, cc + dc
            if line and 0 <= rr < self.n and 0 <= cc < self.n and b[rr][cc] == p:
                out += line
        return out

    def _legal(self, b, p):
        return [
            (r, c) for r in range(self.n) for c in range(self.n) if self._flips(b, r, c, p)
        ]

    def step(self, s, a):
        if "moves" in a:  # 多手一步：依次落子，前一手结果影响后一手
            cur = s
            for mv in a["moves"]:
                cur = self.step(cur, {"r": mv[0], "c": mv[1]})
            return self.env_event(cur, a)
        b = [row[:] for row in s["b"]]
        p = s["turn"]
        r, c = a["r"], a["c"]
        fl = self._flips(b, r, c, p)
        if fl:
            b[r][c] = p
            for rr, cc in fl:
                b[rr][cc] = p
        nxt = 3 - p if self._legal(b, 3 - p) else (p if self._legal(b, p) else 0)
        return self.env_event({"b": b, "turn": nxt}, a)

    def env_event(self, s, a):
        """环境事件（机制 `event`）：**状态改变不来自模型的动作**。

        本域的自然语义是「环境多走一手」：先完成模型这一步自身的转移，再由环境按预告的
        坐标走一手。内部调用 `step` 时传的动作**不带 `env`**，所以递归深度恒为 1。
        动作文本在该步明确预告（announced 变体），模型有信息可用、不是猜。
        """
        ev = (a or {}).get("env") if isinstance(a, dict) else None
        if not ev:
            return s
        return self.step(s, {"r": int(ev["r"]), "c": int(ev["c"])})

    def step_alt(self, s, a):
        """第二实现：先按方向收集"可翻集合"的并集，再统一写入 + 独立的轮次判定。"""
        if "moves" in a:
            cur = s
            for mv in a["moves"]:
                cur = self.step_alt(cur, {"r": mv[0], "c": mv[1]})
            return self.env_event(cur, a)
        p, (r, c) = s["turn"], (a["r"], a["c"])
        b0 = s["b"]
        flip = set()
        if b0[r][c] == 0:
            for dr, dc in self.dirs:
                seq = []
                i = 1
                while True:
                    rr, cc = r + dr * i, c + dc * i
                    if not (0 <= rr < self.n and 0 <= cc < self.n) or b0[rr][cc] == 0:
                        seq = []
                        break
                    if b0[rr][cc] == p:
                        break
                    seq.append((rr, cc))
                    i += 1
                flip |= set(seq)
        b = [row[:] for row in b0]
        if flip:
            b[r][c] = p
            for rr, cc in flip:
                b[rr][cc] = p
        opp_has = any(self._flips(b, x, y, 3 - p) for x in range(self.n) for y in range(self.n))
        me_has = any(self._flips(b, x, y, p) for x in range(self.n) for y in range(self.n))
        return self.env_event({"b": b, "turn": (3 - p) if opp_has else (p if me_has else 0)}, a)

    # ---- 文本 ----
    def rules_prompt(self):
        d = "all eight directions (including diagonals)" if len(self.dirs) == 8 else "the four orthogonal directions (no diagonals)"
        cf = (
            "\nNote: the direction set differs from standard Othello."
            if self.rule.counterfactual else ""
        )
        return (
            f"This is {self.n}x{self.n} Othello (Reversi). X = black, O = white, . = empty.\n"
            f"Move rule: place your own disc on an empty point, then check {d}. If, along a "
            "direction, the placed disc is followed by one or more consecutive opponent discs and "
            "then one of your own discs, all of those opponent discs in that direction flip to "
            "your colour. A move is legal only if it flips at least one disc.\n"
            "After a move it is the opponent's turn; if the opponent has no legal move their turn "
            "is skipped and the same player moves again; if neither player has a legal move the "
            f"game is over.{cf}"
        )

    def render(self, s, notation="default"):
        ch = {0: ".", 1: "X", 2: "O"}
        body = "\n".join("".join(ch[v] for v in row) for row in s["b"])
        t = NAMES.get(s["turn"], "game over")
        return f"{body}\nto move: {t}"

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
        return f"The player to move places a disc at row {a['r']+1}, column {a['c']+1}."

    def parse_state(self, text, notation="default"):
        ch = {".": 0, "X": 1, "O": 2}
        rows, turn = [], None
        for ln in text.strip().splitlines():
            t = ln.strip()
            if t and set(t) <= set(".XO"):
                rows.append([ch[c] for c in t])
                continue
            low = t.lower()
            if "to move" in low:
                import re

                mt = re.search(r"to move\s*:\s*(black|white|game over|\(x\)|\(o\))", low)
                if mt:
                    tok = mt.group(1)
                    turn = 1 if tok in ("black", "(x)") else (2 if tok in ("white", "(o)") else 0)
        if len(rows) != self.n or any(len(r) != self.n for r in rows) or turn is None:
            return None
        return {"b": rows, "turn": turn}

    # ---- 三档通道 ----
    def signature(self, s):
        b = s["b"]
        rb = [sum(1 for v in row if v == 1) for row in b]
        rw = [sum(1 for v in row if v == 2) for row in b]
        cb = [sum(1 for r in range(self.n) if b[r][c] == 1) for c in range(self.n)]
        cw = [sum(1 for r in range(self.n) if b[r][c] == 2) for c in range(self.n)]
        return rb + rw + cb + cw + [s["turn"]]

    def signature_prompt(self):
        return (
            f"the number of black discs in each row ({self.n} integers), then white discs per row "
            f"({self.n}), then black discs per column ({self.n}), then white discs per column "
            f"({self.n}), then who moves next (1 = black, 2 = white, 0 = game over); "
            f"{4*self.n+1} integers separated by spaces"
        )

    def probe(self, s, rng):
        kind = rng.choice(["cell", "count", "turn"])
        if kind == "cell":
            r, c = rng.randrange(self.n), rng.randrange(self.n)
            v = s["b"][r][c]
            return (
                f"What is at row {r+1}, column {c+1}? Answer X, O or . (empty) only.",
                {0: ".", 1: "X", 2: "O"}[v],
            )
        if kind == "count":
            p = rng.choice([1, 2])
            n = sum(1 for row in s["b"] for v in row if v == p)
            return f"How many {NAMES[p]} discs are on the board? Answer with a single integer.", str(n)
        return "Who moves next? Answer 1 (black), 2 (white) or 0 (game over).", str(s["turn"])

    def affordances(self, s):
        if s["turn"] == 0:
            return []
        return [{"r": r, "c": c} for r, c in self._legal(s["b"], s["turn"])]

    def invariants(self, s):
        assert all(v in (0, 1, 2) for row in s["b"] for v in row)
        assert s["turn"] in (0, 1, 2)

    def changed_fields(self, a, b):
        n = sum(
            1 for r in range(self.n) for c in range(self.n) if a["b"][r][c] != b["b"][r][c]
        )
        return n + (1 if a["turn"] != b["turn"] else 0)

    def n_fields(self, s):
        return self.n * self.n + 1


class Generator:
    domain = "othello"
    version = "1.1.0"
    default_rule = RuleSpec("reversi", {"diagonals": True})
    counterfactual_rule = RuleSpec("orthogonal", {"diagonals": False}, counterfactual=True)

    def build(self, seed, knobs: Knobs, rule: RuleSpec):
        return OthelloSystem(int(knobs.extra.get("n", 8)), rule)

    def actions(self, system: OthelloSystem, seed, knobs: Knobs):
        rng = rng_for(seed, "othello_acts")
        st = system.initial()
        acts = []
        from ..core.mechanisms import resolve

        _dyn = resolve("othello", knobs.extra, seed)
        _ev_rate = float((_dyn.get("event") or {}).get("rate", 0.0)) if "event" in _dyn else 0.0
        _ev_rng = rng_for(seed, "othello_events")
        prefer_flips = bool(knobs.extra.get("prefer_high_flips", True))
        plies = max(1, int(knobs.extra.get("plies_per_step", 1)))
        for _ in range(knobs.steps_max):
            moves = []
            cur = st
            for _ply in range(plies):
                cand = system.affordances(cur)
                if not cand:
                    raise ValueError("终局早于 steps_max：轨迹过短")
                if prefer_flips:
                    cand.sort(key=lambda a: -system.changed_fields(cur, system.step(cur, a)))
                    cand = cand[: max(1, len(cand) // 2)]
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
