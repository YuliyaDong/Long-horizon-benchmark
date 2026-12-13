"""Delta-patch reporting channel (`r="delta"`): model outputs only changed fields.

The harness parses the `DELTA:` block, mechanically patches the model's previous
carried state (never the oracle state, so errors still propagate honestly), and
renders the resulting full `STATE:` text for the exact same grading pipeline.
"""

from __future__ import annotations

import copy
import re

MARK_DELTA = "DELTA:"


def delta_instr(domain: str) -> str:
    if domain == "filesys":
        return (
            f"\nAfter the step, DO NOT output the entire filesystem. Output ONLY what changed:\n"
            f"{MARK_DELTA}\n"
            "One change per line:\n"
            "- For every created or modified directory/file, output: SET <exact state line> "
            "(e.g. `SET d 700 /b` or `SET f 644 22 /a/d0/newfile`)\n"
            "- For every deleted directory/file, output: DEL <path> (e.g. `DEL /b/d0/f1`)\n"
            "- If nothing changed, output: NONE\n"
            "Do not output unchanged lines or any explanation."
        )
    if domain == "ledger":
        return (
            f"\nAfter the step, DO NOT output unchanged accounts. Output ONLY what changed:\n"
            f"{MARK_DELTA}\n"
            "One changed line per line, in the exact same syntax as the state:\n"
            "- Only accounts whose bal or hold changed (e.g. `A: bal=895 hold=0`)\n"
            "- `fees=<n>` if fees changed\n"
            "- `clock=<n>` (always include the new clock)\n"
            "- `pending=...` if pending changed (use `pending=(empty)` if it became empty)\n"
            "Do not output unchanged accounts or any explanation."
        )
    if domain == "life":
        return (
            f"\nAfter the step, DO NOT output the entire grid. Output ONLY the cells that flipped:\n"
            f"{MARK_DELTA}\n"
            "One flipped cell per line using 0-indexed `row,col new_char` (where `#` is alive and `.` is dead), "
            "for example:\n"
            "0,3 #\n"
            "2,5 .\n"
            "If no cell changed, output: NONE\n"
            "Do not output unchanged cells or any explanation."
        )
    raise ValueError(f"delta channel not implemented for domain {domain!r}")


def extract_delta_block(text: str) -> str | None:
    parts = re.split(r"(?m)^[ \t]*" + re.escape(MARK_DELTA), text)
    if len(parts) < 2:
        return None
    body = re.split(r"\n\s*(?:SIG:|ANS:|STATE:)", parts[-1])[0]
    lines = []
    for ln in body.strip().splitlines():
        s = ln.strip()
        if s.startswith("```"):
            continue
        if s:
            lines.append(s)
    return "\n".join(lines)


def apply_delta(system, prev_state, reply_text: str) -> str | None:
    """Apply `DELTA:` from `reply_text` onto `prev_state` and return `STATE:\\n<rendered>`.

    Returns None on parse failure (missing DELTA: block or malformed line).
    """
    block = extract_delta_block(reply_text)
    if block is None:
        return None
    dom = system.domain
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    if not lines:
        return None
    if len(lines) == 1 and lines[0].upper() == "NONE":
        return f"STATE:\n{system.render(prev_state)}"

    st = copy.deepcopy(prev_state)
    if dom == "filesys":
        nodes = st["nodes"]
        for ln in lines:
            if ln.upper() == "NONE":
                continue
            m_del = re.match(r"^DEL\s+(\S+)$", ln, re.IGNORECASE)
            if m_del:
                nodes.pop(m_del.group(1), None)
                continue
            body = re.sub(r"^SET\s+", "", ln, flags=re.IGNORECASE).strip()
            m_d = re.match(r"^d\s+([0-7]{3,4})\s+(\S+)$", body)
            if m_d:
                nodes[m_d.group(2)] = {"t": "d", "mode": int(m_d.group(1), 8)}
                continue
            m_f = re.match(r"^f\s+([0-7]{3,4})\s+(-?\d+)\s+(\S+)$", body)
            if m_f:
                nodes[m_f.group(3)] = {"t": "f", "mode": int(m_f.group(1), 8), "size": int(m_f.group(2))}
                continue
            return None
        return f"STATE:\n{system.render(st)}"

    if dom == "ledger":
        for ln in lines:
            if ln.upper() == "NONE":
                continue
            ln_clean = re.sub(r"^SET\s+", "", ln, flags=re.IGNORECASE).strip()
            m_acct = re.match(r"^([A-Za-z_][\w]*)\s*:\s*bal\s*=\s*(-?\d+)\s+hold\s*=\s*(-?\d+)$", ln_clean)
            if m_acct:
                st["bal"][m_acct.group(1)] = int(m_acct.group(2))
                st["hold"][m_acct.group(1)] = int(m_acct.group(3))
                continue
            m_fee = re.match(r"^fees\s*=\s*(-?\d+)$", ln_clean)
            if m_fee:
                st["fees"] = int(m_fee.group(1))
                continue
            m_clk = re.match(r"^clock\s*=\s*(-?\d+)$", ln_clean)
            if m_clk:
                st["clock"] = int(m_clk.group(1))
                continue
            if ln_clean.startswith("pending="):
                body = ln_clean.split("=", 1)[1].strip()
                pending = []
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
                st["pending"] = pending
                continue
            return None
        return f"STATE:\n{system.render(st)}"

    if dom == "life":
        h, w = len(st), len(st[0])
        for ln in lines:
            if ln.upper() == "NONE":
                continue
            # Accept `r,c #`, `(r,c) -> #`, `(r, c) #`, `r c #`
            m = re.match(r"^\(?\s*(\d+)\s*[,\s]\s*(\d+)\s*\)?\s*(?:->|:|=)?\s*([#.01])$", ln)
            if not m:
                return None
            r_i, c_i, ch = int(m.group(1)), int(m.group(2)), m.group(3)
            if not (0 <= r_i < h and 0 <= c_i < w):
                return None
            st[r_i][c_i] = 1 if ch in "#1" else 0
        return f"STATE:\n{system.render(st)}"

    return None


def make_oracle_delta(system, prev_state, next_state) -> str:
    """Build the exact minimal ground-truth `DELTA:` block between two states (for testing)."""
    dom = system.domain
    out = [MARK_DELTA]
    if dom == "filesys":
        p_nodes, n_nodes = prev_state["nodes"], next_state["nodes"]
        for path in sorted(set(p_nodes) - set(n_nodes)):
            out.append(f"DEL {path}")
        for path in sorted(n_nodes):
            if p_nodes.get(path) != n_nodes[path]:
                nd = n_nodes[path]
                if nd["t"] == "d":
                    out.append(f"SET d {oct(nd['mode'])[2:]} {path}")
                else:
                    out.append(f"SET f {oct(nd['mode'])[2:]} {nd['size']:>4d} {path}")
    elif dom == "ledger":
        for k in sorted(next_state["bal"]):
            if prev_state["bal"].get(k) != next_state["bal"][k] or prev_state["hold"].get(k) != next_state["hold"][k]:
                out.append(f"{k}: bal={next_state['bal'][k]} hold={next_state['hold'][k]}")
        if prev_state["fees"] != next_state["fees"]:
            out.append(f"fees={next_state['fees']}")
        if prev_state["clock"] != next_state["clock"]:
            out.append(f"clock={next_state['clock']}")
        if prev_state.get("pending") != next_state.get("pending"):
            for ln in system.render(next_state).splitlines():
                if ln.startswith("pending="):
                    out.append(ln)
    elif dom == "life":
        for r in range(len(next_state)):
            for c in range(len(next_state[0])):
                if prev_state[r][c] != next_state[r][c]:
                    out.append(f"{r},{c} {'#' if next_state[r][c] else '.'}")
    if len(out) == 1:
        out.append("NONE")
    return "\n".join(out)
