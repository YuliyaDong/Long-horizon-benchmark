"""Core benchmark tests for life, ledger, filesys, grading, protocol, and client."""

from __future__ import annotations

import pytest

from eval.grading.channels import GRADING_RULES, grade_state
from eval.runner.cases import cases_for_cell
from eval.runner.client import LiteLLMClient, OAIClient, Reply, Usage
from eval.runner.protocol import Arm, run_instance
from task_generator.core import registry
from task_generator.core.driver import generate_one


def test_six_active_domains_registered() -> None:
    assert set(registry.DOMAINS) == {"life", "ledger", "filesys", "git", "sql", "sched"}
    assert registry.resolve_domain("gol") == "life"
    assert registry.resolve_domain("fs") == "filesys"
    assert registry.resolve_domain("repo") == "git"
    assert registry.resolve_domain("db") == "sql"
    assert registry.resolve_domain("scheduler") == "sched"


@pytest.mark.parametrize(
    ("domain", "cell", "seed"),
    [
        ("life", "w1s48", 1003),
        ("ledger", "w4s150+defer", 1000),
        ("filesys", "w3s48@batch4", 1000),
        ("filesys", "w4s48@batch6", 1000),
        ("filesys", "w5s48@batch8", 1000),
        ("filesys", "w6s48@batch12", 1000),
        ("git", "w4s48@batch4", 1000),
        ("sql", "w4s48@batch5", 1000),
        ("sched", "w4s48@batch3", 1000),
    ],
)
def test_flagship_cells_pass_all_gates_and_are_deterministic(domain: str, cell: str, seed: int) -> None:
    gen = registry.get(domain)
    knobs = registry.cell_knobs(domain, cell)
    inst1, tr1, sys1 = generate_one(gen, seed, knobs, write=False)
    inst2, tr2, _ = generate_one(gen, seed, knobs, write=False)
    assert all(inst1.gates.values()), (domain, cell, inst1.gate_notes)
    assert inst1.instance_id == inst2.instance_id
    assert tr1.states == tr2.states
    assert tr1.actions == tr2.actions
    assert sys1.parse_state(sys1.render(tr1.states[0])) == tr1.states[0]
    assert sys1.parse_state(sys1.render(tr1.states[-1])) == tr1.states[-1]


def test_filesys_batch_cells_node_bounds_and_op_counts() -> None:
    gen = registry.get("filesys")
    for cell, k in (
        ("w3s48@batch4", 4),
        ("w4s48@batch6", 6),
        ("w5s48@batch8", 8),
        ("w6s48@batch12", 12),
    ):
        inst, trace, _ = generate_one(gen, 1000, registry.cell_knobs("filesys", cell), write=False)
        assert all(inst.gates.values()), (cell, inst.gate_notes)
        assert all(a["op"] == "batch" and len(a["cmds"]) == k for a in trace.actions)
        assert max(len(s["nodes"]) for s in trace.states) <= 65


def test_g2_grading_rejects_multiple_state_blocks() -> None:
    assert GRADING_RULES == "g2"
    _, system, tr = cases_for_cell("filesys", "w3s48@batch4", 1, 1000)[0]
    truth = tr.states[1]
    good = "STATE:\n" + system.render(truth)
    ok, diag = grade_state(good, system, truth)
    assert ok and not diag.get("parse_fail")

    dup = good + "\n\n" + good
    ok_dup, diag_dup = grade_state(dup, system, truth)
    assert not ok_dup and diag_dup.get("multi_state")

    ok_bad, diag_bad = grade_state("not a valid state", system, truth)
    assert not ok_bad and diag_bad.get("parse_fail")


def test_protocol_win8_starts_with_user_retry_usage_and_reasoning() -> None:
    _, system, tr = cases_for_cell("filesys", "w3s48@batch4", 1, 1000)[0]
    arm = Arm(m="w8", k=1, r="snapshot")

    class SpyClient:
        model = "spy"

        def __init__(self) -> None:
            self.roles: list[str] = []
            self.calls = 0

        def chat(self, msgs, **kw):
            self.calls += 1
            self.roles.append(msgs[1]["role"])
            if self.calls == 2:
                return Reply(text="bad format", usage=Usage(prompt_tok=10, completion_tok=5, calls=1))
            return Reply(
                text="STATE:\n" + kw["oracle"],
                usage=Usage(prompt_tok=20, completion_tok=10, calls=1),
                reasoning="thought-trace",
            )

    spy, tx = SpyClient(), []
    rec = run_instance(system, tr, arm, spy, probe=False, format_retries=1, transcript=tx)
    assert rec.first_dev is None
    assert all(r == "user" for r in spy.roles), spy.roles
    assert len(tx[1]["usage"]) == 2 and tx[1]["usage"][1].get("retry") is True
    assert tx[0].get("reasoning") == "thought-trace"


def test_protocol_replay_and_error_cost_accounting() -> None:
    _, system, tr = cases_for_cell("ledger", "w2s48", 1, 1000)[0]
    arm = Arm(m="inf", k=1, r="snapshot")

    class TruthClient:
        model = "truth"

        def __init__(self) -> None:
            self.calls = 0

        def chat(self, msgs, **kw):
            self.calls += 1
            return Reply(text="STATE:\n" + kw["oracle"], usage=Usage(10, 5, 0, 1.0, 1, 0, 0.25))

    tx_full: list[dict] = []
    rec_full = run_instance(system, tr, arm, TruthClient(), probe=False, transcript=tx_full, stop_at_first_dev=True)
    assert rec_full.first_dev is None

    n = 5
    resumed_cli = TruthClient()
    rec_res = run_instance(system, tr, arm, resumed_cli, probe=False, stop_at_first_dev=True, replay=tx_full[:n])
    assert rec_res.resumed_from == n
    assert resumed_cli.calls == len(tr.states) - 1 - n

    class FailsAtStep3:
        model = "fail3"

        def __init__(self) -> None:
            self.n = 0

        def chat(self, msgs, **kw):
            self.n += 1
            if self.n == 3:
                raise RuntimeError("boom")
            return Reply(text="STATE:\n" + kw["oracle"], usage=Usage(10, 5, 0, 1.0, 1, 0, 0.25))

    rec_err = run_instance(system, tr, arm, FailsAtStep3(), probe=False)
    assert rec_err.error and rec_err.error.startswith("step3")
    assert rec_err.usd == 0.5
    assert rec_err.usage["calls"] == 2


def test_client_effort_mapping_and_gemini_clamp() -> None:
    assert OAIClient._effort(5) == "xhigh"
    assert OAIClient._effort(4) == "max"
    assert OAIClient._effort(3) == "high"

    gem = object.__new__(LiteLLMClient)
    gem._gemini = True
    assert gem._reasoning_params(4) == {
        "thinkingConfig": {"thinkingLevel": "HIGH", "includeThoughts": True}
    }

    cld = object.__new__(LiteLLMClient)
    cld._gemini = False
    assert cld._reasoning_params(4) == {"reasoning_effort": "max"}


@pytest.mark.parametrize(
    ("domain", "cell", "seed"),
    [
        ("life", "w1s48", 1003),
        ("ledger", "w4s150+defer", 1000),
        ("filesys", "w6s48@batch12", 1000),
        ("git", "w4s48@batch4", 1000),
        ("sql", "w4s48@batch5", 1000),
        ("sched", "w4s48@batch3", 1000),
    ],
)
def test_delta_channel_exact_roundtrip_and_protocol(domain: str, cell: str, seed: int) -> None:
    from eval.runner.delta import apply_delta, make_oracle_delta

    _, system, tr = cases_for_cell(domain, cell, 1, seed, strict_seeds=True, gate_output_budget=524288)[0]
    for t in range(1, len(tr.states)):
        delta_txt = make_oracle_delta(system, tr.states[t - 1], tr.states[t])
        patched = apply_delta(system, tr.states[t - 1], delta_txt)
        assert patched is not None
        ok, diag = grade_state(patched, system, tr.states[t], tr.states[t - 1])
        assert ok, (domain, t, diag)

    # Also verify protocol execution under hist.delta and periodic reset8.delta
    class OracleDeltaClient:
        model = "oracle-delta"

        def __init__(self) -> None:
            self.step = 0
            self.msg_lens: list[int] = []

        def chat(self, msgs, **kw):
            self.step += 1
            self.msg_lens.append(len(msgs))
            txt = make_oracle_delta(system, tr.states[self.step - 1], tr.states[self.step])
            return Reply(text=txt, usage=Usage(prompt_tok=20, completion_tok=10, calls=1))

    rec = run_instance(system, tr, Arm(m="inf", k=1, r="delta"), OracleDeltaClient(), probe=False)
    assert rec.first_dev is None
    assert all(rec.step_ok)

    cli_r8 = OracleDeltaClient()
    rec_r8 = run_instance(system, tr, Arm(m="r8", k=1, r="delta"), cli_r8, probe=False)
    assert rec_r8.first_dev is None
    assert cli_r8.msg_lens[0] == 2 and cli_r8.msg_lens[8] == 2  # reset at step 9


def test_git_lca_direct_ancestor_and_sched_numeric_id_tiebreak() -> None:
    from task_generator.git import _lca_alt, _lca_bfs
    from task_generator.sched import SchedSystem

    # Direct ancestor c2 must beat c0 even when shortcut c9->c8->c1->c0 has smaller max(d1, d2)
    commits = {
        "c0": {"p": []}, "c1": {"p": ["c0"]}, "c2": {"p": ["c0"]},
        "c6": {"p": ["c2"]}, "c7": {"p": ["c6"]}, "c8": {"p": ["c7", "c1"]}, "c9": {"p": ["c8"]},
    }
    assert _lca_bfs(commits, "c2", "c9") == "c2"
    assert _lca_alt(commits, "c2", "c9") == "c2"

    # Numeric job ID tie-break: J65 must dispatch before J110 when capacity only fits one
    sys_s = SchedSystem(registry.get("sched").default_rule, seed=1)
    st = {
        "tick": 10, "next_job": 111, "cap_cpu": 4, "cap_mem": 12,
        "jobs": {
            "J65": {"status": "WAIT", "prio": 1, "cpu": 4, "mem": 9, "lock": "none", "rem": 3, "deps": []},
            "J110": {"status": "WAIT", "prio": 1, "cpu": 4, "mem": 12, "lock": "none", "rem": 4, "deps": []},
        },
    }
    nxt1 = sys_s.step(st, {"op": "scale", "cpu": 4, "mem": 12})
    nxt2 = sys_s.step_alt(st, {"op": "scale", "cpu": 4, "mem": 12})
    assert nxt1 == nxt2
    assert nxt1["jobs"]["J65"]["status"] == "RUN" and nxt1["jobs"]["J110"]["status"] == "WAIT"


def test_git_live_ops_and_sql_coupled_ops() -> None:
    # Verify git patch / rebase / squash / amend dual-oracle parity on w8s64@batch16
    for dom, cell in (("git", "w8s64@batch16"), ("sql", "w8s64@batch16"), ("sched", "w6s64@batch12")):
        gen = registry.get(dom)
        knobs = registry.cell_knobs(dom, cell)
        inst, tr, sys_obj = generate_one(gen, 1000, knobs, write=False)
        assert all(inst.gates.values()), (dom, cell, inst.gate_notes)
        for t in range(1, min(12, len(tr.states))):
            assert sys_obj.step_alt(tr.states[t - 1], tr.actions[t - 1]) == tr.states[t]




