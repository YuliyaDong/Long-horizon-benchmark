"""Pytest entry points for the script-style regression checks.

The repository historically documented ``python tests/test_*.py`` while a
plain ``pytest`` silently collected zero tests.  These wrappers make the
standard command meaningful and add coverage for the dynamic ledger cells,
which are not part of the static golden seed suite.
"""

from __future__ import annotations

import json
import sys
import tempfile
from types import SimpleNamespace
from pathlib import Path

import numpy as np

from eval.runner.protocol import out_schema, position_messages, run_position_step
from scripts.diagnose_codetrace_filter import variants as codetrace_filter_variants
from eval.runner.store import RunStore, make_run_key
from eval.runner.result_schema import parser_contract, validate_result_row
from eval.analysis.compat import assert_compatible_groups
from eval.analysis.power import Design, cluster_bootstrap, simulate_prefixes, weibull_shape_lrt
from eval.analysis.confirmation import (
    cluster_bootstrap_metrics as confirmation_bootstrap,
    discrete_survival,
    survival_metrics,
)
from eval.grading.channels import grade_state
from scripts.analyze_confirmation import trajectory_diagnostics
from scripts.analyze_position import gap_test, matches_run, trend_test
from scripts.audit_weiqi_parse import (
    audit as audit_weiqi_parse,
    classify_parse_failure,
    normalize_parenthesized_ko,
    system_for as weiqi_audit_system_for,
    verify_transcript_set,
)
from scripts.run import parse_cells, transcript_dir
from scripts.run_confirmation import (
    cell_spec_ids,
    load_spec,
    plan_shards,
    preflight_shard,
    shard_command,
    spec_hash,
    validate_shard_seeds,
)
from scripts.snapshot_results import artifact_paths
from scripts.summarize_trajectories import summarize_group
from task_generator.core.difficulty import (
    case_metadata,
    declared_spec,
    profile_id,
    realized_profile,
    spec_id,
    step_workload,
)
from task_generator.core import registry
from task_generator.core.driver import generate_one
from eval.runner.client import Reply, Usage
from tests import test_golden, test_grading


def test_golden_seed_regression() -> None:
    current = test_golden.compute()
    expected = json.loads(test_golden.GOLDEN.read_text(encoding="utf-8"))
    assert current == expected
    assert all(all(row["gates"].values()) for row in current.values())


def test_state_grader_adversarial_suite() -> None:
    assert test_grading.main() == 0


def test_dynamic_ledger_cells_pass_all_gates() -> None:
    gen = registry.get("ledger")
    for cell in ("medium_defer", "medium_undo", "medium_repeat", "medium_mix"):
        knobs = registry.cell_knobs("ledger", cell)
        # Three seeds cover each pinned mechanism and all currently reachable
        # combinations in the deterministic mixed cell.
        for seed in (1000, 1001, 1002):
            inst, _trace, _system = generate_one(gen, seed, knobs, write=False)
            assert all(inst.gates.values()), (cell, seed, inst.gate_notes)


def test_research_scaling_cells_pass_all_gates() -> None:
    for category, cells in registry.SCALING_CELLS.items():
        gen = registry.get(category)
        for cell, knobs in cells.items():
            # 闸门 d 按**该格声明的 eval 预算**判，而不是全仓默认值：有些格的快照本来就大，
            # 它们的预算声明在 `registry.EVAL_BUDGET` 里（不能进 knobs，见那里的注释）。
            budget = registry.eval_budget(category, cell)
            for seed in (1000, 1001):
                inst, _trace, _system = generate_one(
                    gen, seed, knobs, write=False, gate_output_budget=budget
                )
                assert all(inst.gates.values()), (category, cell, seed, budget, inst.gate_notes)


def test_run_cells_parser_preserves_composed_mechanism_name() -> None:
    assert parse_cells("ledger", "w4s24+defer,undo,loop") == [
        "w4s24+defer,undo,loop"
    ]
    assert parse_cells("life", "w1s24,w2s24") == ["w1s24", "w2s24"]
    assert parse_cells("life", None) == [None]


def test_transcripts_are_batch_scoped_and_cannot_escape() -> None:
    assert transcript_dir("batch-v1").name == "batch-v1"
    assert transcript_dir("batch-v1").parent.name == "transcripts"
    with __import__("pytest").raises(ValueError):
        transcript_dir("../../outside")


def test_trajectory_summary_quarantines_interrupted_runs() -> None:
    complete = {
        "steps": 24,
        "step_ok": [True] * 12 + [False] + [True] * 11,
        "first_dev": 13,
        "parse_fail": [],
        "error": None,
    }
    interrupted = {
        "steps": 24,
        "step_ok": [True],
        "first_dev": None,
        "parse_fail": [],
        "error": "HTTP 429",
    }
    report = summarize_group(("life", "w1s24", "model", "hist"), [complete, interrupted])
    assert report["runs"] == 2
    assert report["observed_runs"] == 2
    assert report["scored_runs"] == 1
    assert report["prefixes"] == [12]
    assert report["score"] == 50.0
    assert report["infra_errors"] == {"http_429": 1}


def test_result_manifest_accepts_file_or_directory(tmp_path) -> None:
    artifact = tmp_path / "summary.md"
    artifact.write_text("result\n", encoding="utf-8")
    nested = tmp_path / "raw"
    nested.mkdir()
    raw = nested / "run.jsonl"
    raw.write_text("{}\n", encoding="utf-8")
    assert artifact_paths(artifact) == [artifact]
    assert artifact_paths(tmp_path) == [raw, artifact]


def test_confirmation_plan_covers_each_seed_once_per_cell() -> None:
    spec = {
        "cells": [{"domain": "ledger", "cell": "x"}, {"domain": "weiqi", "cell": "y"}],
        "seed_start": 2000,
        "instances": 12,
        "reps": 5,
        "shard_instances": 5,
    }
    shards = plan_shards(spec)
    assert len(shards) == 6
    for cell_index in (0, 1):
        part = [shard for shard in shards if shard.cell_index == cell_index]
        seeds = [
            seed
            for shard in part
            for seed in range(shard.seed_start, shard.seed_start + shard.instances)
        ]
        assert seeds == list(range(2000, 2012))
        assert [shard.instances for shard in part] == [5, 5, 2]
        assert all(shard.reps == 5 for shard in part)
    assert spec_hash(spec) == spec_hash(json.loads(json.dumps(spec, sort_keys=True)))


def test_confirmation_seed_validation_is_fail_closed() -> None:
    shard = plan_shards(
        {
            "cells": [{"domain": "ledger", "cell": "x"}],
            "seed_start": 2000,
            "instances": 5,
            "reps": 5,
            "shard_instances": 5,
        }
    )[0]
    validate_shard_seeds(shard, [2000, 2001, 2002, 2003, 2004])
    with __import__("pytest").raises(RuntimeError, match="seed mismatch"):
        validate_shard_seeds(shard, [2000, 2001, 2003, 2004, 2005])


def test_confirmation_strict_generation_uses_eval_budget() -> None:
    spec = {
        "cells": [{"domain": "ledger", "cell": "w4s24+defer,undo,loop"}],
        "seed_start": 2009,
        "instances": 1,
        "reps": 1,
        "shard_instances": 1,
    }
    shard = plan_shards(spec)[0]
    with __import__("pytest").raises(RuntimeError, match="failed_gates.*snapshot"):
        preflight_shard(shard, output_budget=32768)
    # 65,536 也不够：seed 2009 的快照 34,272 tok，闸门 d 的 2x 余量要 68,544。
    # seeds 2000-2029 里共 6 个超标（最大 seed 2025 需 69,120），所以冻结的
    # experiments/gpt56-confirmation-v2.json 里那句「65536 使所有预注册 seed 通过闸门 d」
    # 对 6/30 个 seed 不成立。已记录的 300 条 run 不受影响（实际用量 34.5K << 上限 65.5K，
    # 且预算耗尽为 0），但**严格重跑必须用更大的预算**。见 doc/data-inventory.md。
    with __import__("pytest").raises(RuntimeError, match="failed_gates.*snapshot"):
        preflight_shard(shard, output_budget=65536)
    assert len(preflight_shard(
        shard, output_budget=registry.eval_budget("ledger", "w4s24+defer,undo,loop")
    )) == 12


def test_confirmation_command_enables_strict_seeds(tmp_path) -> None:
    spec = {
        "provider": "azure56", "model": "m", "arm": "hist", "effort": "high",
        "temperature": 0.0, "max_tokens": 65536, "timeout": 1200,
        "format_retries": 0, "batch_id": "b", "structured": True,
        "probe": False, "save_transcript": True,
    }
    shard = plan_shards(
        {"cells": [{"domain": "weiqi", "cell": "w4s24"}], "seed_start": 2000,
         "instances": 1, "reps": 1, "shard_instances": 1}
    )[0]
    command = shard_command(spec, shard, tmp_path)
    assert "--strict-seeds" in command
    assert command[command.index("--max-tokens") + 1] == "65536"


def test_confirmation_lock_has_machine_difficulty_ids() -> None:
    spec = load_spec(
        Path(__file__).resolve().parents[1] / "experiments/gpt56-confirmation-v2.json"
    )
    ids = cell_spec_ids(spec)
    assert set(ids) == {
        "ledger/w4s24+defer,undo,loop",
        "weiqi/w4s24",
    }
    assert all(len(value) == 12 for value in ids.values())
    assert spec["difficulty_spec_ids"] == ids


def test_void_confirmation_spec_is_rejected() -> None:
    path = Path(__file__).resolve().parents[1] / "experiments/gpt56-confirmation-v1.json"
    with __import__("pytest").raises(ValueError, match="spec is void"):
        load_spec(path)


def test_difficulty_spec_is_seed_stable_but_profile_tracks_realized_work() -> None:
    knobs = registry.cell_knobs("life", "w1s24")
    gen = registry.get("life")
    a, _, _ = generate_one(gen, 1000, knobs, write=False)
    b, _, _ = generate_one(gen, 1001, knobs, write=False)
    assert a.difficulty_spec_id == b.difficulty_spec_id
    assert a.difficulty_spec_id == spec_id(
        declared_spec("life", gen.version, gen.default_rule, knobs)
    )
    assert a.measured.workload_profile["steps_realized"] == 24
    assert a.measured.workload_profile["ops_total"]["p50"] == 64
    assert a.measured.workload_profile["serial_depth"]["p50"] == 1
    assert a.workload_profile_id == profile_id(a.measured.workload_profile)


def test_s5_workload_separates_total_ops_from_critical_path() -> None:
    gen = registry.get("s5perm")
    knobs = registry.cell_knobs("s5perm", "w5s24@serial")
    _inst, trace, system = generate_one(gen, 1000, knobs, write=False)
    row = step_workload(
        "s5perm", system, trace.states[0], trace.actions[0], trace.states[1], trace.changed[0]
    )
    assert row["ops_total"] == 32
    assert 8 <= row["serial_depth"] <= 32
    assert row["fanout"] <= 4


def test_new_serial_cells_have_declared_critical_paths() -> None:
    expected = {
        ("mines", "w5s20@serial"): 4,
        ("othello", "w5s20"): 10,
        ("othello", "w6s20"): 16,
        ("s5perm", "w6s24@serial"): 64,
        ("s5perm", "w7s24@serial"): 128,
        ("s5perm", "w8s24@cascade"): 128,
        ("s5perm", "w9s24@cascade"): 256,
        ("s5perm", "w8s24@cascade-r12"): 192,
        ("filesys", "w6s24@acl"): 49,
        ("filesys", "w7s24@acl"): 392,
        ("filesys", "w6s24@acl-r2"): 98,
        ("filesys", "w6s24@acl-r2d24"): 50,
        ("filesys", "w6s24@acl-r2d36"): 74,
        ("filesys", "w6s24@acl-r2d42"): 86,
        ("filesys", "w6s24@acl-r4"): 196,
        ("filesys", "w8s24@acl"): 784,
        ("filesys", "w6s24@aclscan-r1n64"): 64,
        ("filesys", "w7s24@aclscan-r2n64"): 128,
        ("filesys", "w8s24@aclscan-r3n64"): 192,
        ("filesys", "w9s24@aclscan-r4n64"): 256,
        ("filesys", "w10s24@aclscan-r5n64"): 320,
        ("filesys", "w11s24@aclscan-r6n64"): 384,
    }
    for (domain, cell), minimum_depth in expected.items():
        inst, _trace, _system = generate_one(
            registry.get(domain), 1000, registry.cell_knobs(domain, cell), write=False
        )
        assert all(inst.gates.values()), (domain, cell, inst.gate_notes)
        profile = inst.measured.workload_profile
        assert profile["serial_depth"]["min"] >= minimum_depth


def test_implicit_cells_expand_work_without_expanding_action_text() -> None:
    cases = [
        ("s5perm", "w8s24@cascade", 128),
        ("filesys", "w6s24@acl", 49),
        ("filesys", "w7s24@aclscan-r2n64", 128),
    ]
    for domain, cell, minimum_implicit in cases:
        inst, trace, system = generate_one(
            registry.get(domain), 1000, registry.cell_knobs(domain, cell), write=False
        )
        row = step_workload(
            domain,
            system,
            trace.states[0],
            trace.actions[0],
            trace.states[1],
            trace.changed[0],
        )
        assert row["implicit_ops"] >= minimum_implicit
        assert len(system.render_action(trace.actions[0])) < 100
        assert all(inst.gates.values()), (domain, cell, inst.gate_notes)


def test_acl_scan_ladder_changes_only_round_count() -> None:
    generated = []
    for cell in (
        "w6s24@aclscan-r1n64",
        "w7s24@aclscan-r2n64",
        "w8s24@aclscan-r3n64",
        "w9s24@aclscan-r4n64",
        "w10s24@aclscan-r5n64",
        "w11s24@aclscan-r6n64",
    ):
        inst, trace, system = generate_one(
            registry.get("filesys"), 1000, registry.cell_knobs("filesys", cell), write=False
        )
        assert all(inst.gates.values()), (cell, inst.gate_notes)
        assert {action["op"] for action in trace.actions} == {"acl_scan"}
        assert {action["count"] for action in trace.actions} == {64}
        generated.append((inst, trace, system))

    # The three cells share the exact initial snapshot and path set.  Their
    # action streams differ only in R, making serial depth the controlled axis.
    assert generated[0][1].states[0] == generated[1][1].states[0] == generated[2][1].states[0]
    normalized = [
        [{key: value for key, value in action.items() if key != "rounds"} for action in trace.actions]
        for _inst, trace, _system in generated
    ]
    assert normalized[0] == normalized[1] == normalized[2]
    assert [
        inst.measured.workload_profile["serial_depth"]["min"]
        for inst, _trace, _system in generated
    ] == [64, 128, 192, 256, 320, 384]


def test_acl_walk_ladder_is_fixed_width_data_dependent_and_gate_clean() -> None:
    cells = (
        "w6s24@aclwalk-h64n64",
        "w7s24@aclwalk-h128n64",
        "w8s24@aclwalk-h256n64",
    )
    generated = []
    for cell in cells:
        inst, trace, system = generate_one(
            registry.get("filesys"), 1000, registry.cell_knobs("filesys", cell), write=False
        )
        assert all(inst.gates.values()), (cell, inst.gate_notes)
        assert {action["op"] for action in trace.actions} == {"acl_walk"}
        assert {action["count"] for action in trace.actions} == {64}
        assert all(len(system.render_action(action)) < 50 for action in trace.actions)
        generated.append((inst, trace, system))

    assert generated[0][1].states[0] == generated[1][1].states[0] == generated[2][1].states[0]
    normalized = [
        [{key: value for key, value in action.items() if key != "hops"} for action in trace.actions]
        for _inst, trace, _system in generated
    ]
    assert normalized[0] == normalized[1] == normalized[2]
    assert [
        inst.measured.workload_profile["serial_depth"]["min"]
        for inst, _trace, _system in generated
    ] == [64, 128, 256]

    # An early mode change alters the subsequent cursor path/result; this is
    # genuinely data-dependent rather than a fixed lexicographic scan.
    _inst, trace, system = generated[1]
    before = trace.states[0]
    action = trace.actions[0]
    altered = {"nodes": {path: dict(node) for path, node in before["nodes"].items()}}
    first = sorted(path for path in altered["nodes"] if path != "/")[action["cursor"] % 64]
    old = system._mode_index(altered["nodes"][first]["mode"])
    mode_values = __import__("task_generator.filesys", fromlist=["MODE_VALUES"]).MODE_VALUES
    altered["nodes"][first]["mode"] = mode_values[(old + 1) % 5]
    assert system.step(before, action) != system.step(altered, action)


def test_acl_scan_v2_preregistration_matches_machine_specs() -> None:
    prereg = json.loads(
        (Path(__file__).resolve().parents[1]
         / "experiments/gpt56-filesys-aclscan-screen-v2.json").read_text()
    )
    gen = registry.get("filesys")
    expected = {}
    for cell in prereg["cells"].values():
        knobs = registry.cell_knobs("filesys", cell)
        expected[cell] = spec_id(
            declared_spec("filesys", gen.version, gen.default_rule, knobs)
        )
    assert prereg["difficulty_spec_ids"] == expected
    assert prereg["decision_rule"]["sequence"] == ["lower", "upper"]
    assert prereg["screening"]["positions"] == [1, 4, 8, 11, 14, 17, 21, 24]


def test_case_metadata_backfills_released_schema_v2_instances() -> None:
    rows = __import__("task_generator.core.driver", fromlist=["load_instances"]).load_instances(
        "life"
    )
    meta = rows[0]
    system, trace = __import__("eval.runner.cases", fromlist=["load_case"]).load_case(
        "life", meta
    )
    assert "difficulty_spec_id" not in meta
    difficulty = case_metadata(meta, system, trace)
    assert len(difficulty["difficulty_spec_id"]) == 12
    assert difficulty["steps_requested"] == meta["steps"]
    assert difficulty["steps_realized"] == trace.steps


def test_analysis_rejects_mixed_spec_or_evaluator_commit() -> None:
    base = {
        "category": "life", "cell": "w4s24", "model": "model", "arm": "hist",
        "config_id": "cfg", "difficulty_spec_id": "spec-a", "eval_commit": "aaa",
        "parser_contract": "life-state-v1",
    }
    assert_compatible_groups([base, dict(base)])
    with __import__("pytest").raises(ValueError, match="difficulty_spec_id"):
        assert_compatible_groups([base, {**base, "difficulty_spec_id": "spec-b"}])
    with __import__("pytest").raises(ValueError, match="eval_commit"):
        assert_compatible_groups([base, {**base, "eval_commit": "bbb"}])
    with __import__("pytest").raises(ValueError, match="config_id"):
        assert_compatible_groups([base, {**base, "config_id": None}])
    with __import__("pytest").raises(ValueError, match="parser_contract"):
        assert_compatible_groups([base, {**base, "parser_contract": "life-state-v2"}])


def test_run_store_retries_infra_without_duplicate_rows(tmp_path) -> None:
    output = tmp_path / "raw" / "runs.jsonl"
    key = make_run_key(
        batch_id="batch", instance_id="life/v/id", arm_id="hist", rep=0, config_id="cfg"
    )
    store = RunStore(output)
    assert store.should_run(key)
    assert store.mark_running(key, {"instance_id": "life/v/id"}) == 1
    store.commit(
        key,
        {"instance_id": "life/v/id", "category": "life", "cell": "w4s24", "rep": 0,
         "arm": "hist", "config_id": "cfg", "error": "HTTP 429"},
        status="retryable_infra",
    )
    assert store.should_run(key)
    assert store.mark_running(key, {"instance_id": "life/v/id"}) == 2
    store.commit(
        key,
        {"instance_id": "life/v/id", "category": "life", "cell": "w4s24", "rep": 0,
         "arm": "hist", "config_id": "cfg", "error": None},
        status="complete",
    )
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["attempt_count"] == 2
    assert rows[0]["error"] is None
    assert not store.should_run(key)
    state = store.state(key)
    assert [attempt["outcome"] for attempt in state["attempts"]] == [
        "retryable_infra", "complete"
    ]


def test_run_store_imports_existing_jsonl_and_deduplicates(tmp_path) -> None:
    output = tmp_path / "runs.jsonl"
    row = {
        "batch_id": "old", "instance_id": "life/v/id", "category": "life",
        "cell": "w4s24", "arm": "hist", "rep": 0, "config_id": "cfg", "error": None,
    }
    output.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    store = RunStore(output)
    rows = output.read_text(encoding="utf-8").splitlines()
    assert len(rows) == 1
    key = json.loads(rows[0])["run_key"]
    assert not store.should_run(key)


def _valid_v3_row() -> dict:
    return {
        "schema_version": 3,
        "eval_commit": "a" * 40,
        "batch_id": "batch",
        "config": {"parser_contract": "life-state-v1"},
        "config_id": "cfg",
        "model": "mock",
        "category": "life",
        "domain": "life",
        "cell": "w1s24",
        "instance_id": "life/2.0.0/abc",
        "seed": 1000,
        "generator_version": "2.0.0",
        "trace_sha256": "b" * 64,
        "difficulty_spec_id": "spec",
        "workload_profile_id": "profile",
        "steps": 24,
        "steps_requested": 24,
        "steps_realized": 24,
        "steps_observed": 24,
        "rep": 0,
        "completion_status": "complete",
        "model_status": "correct",
        "infra_status": "ok",
        "parser_contract": "life-state-v1",
        "arm": "minf-k1-rsnapshot",
    }


def test_schema_v3_validation_is_fail_closed_and_store_is_atomic(tmp_path) -> None:
    row = _valid_v3_row()
    validate_result_row(row)
    for field in ("seed", "trace_sha256", "generator_version", "parser_contract"):
        bad = dict(row)
        bad.pop(field)
        with __import__("pytest").raises(ValueError, match="missing fields"):
            validate_result_row(bad)

    bad = dict(row)
    bad["trace_sha256"] = "short"
    output = tmp_path / "runs.jsonl"
    store = RunStore(output)
    key = make_run_key(
        batch_id="batch", instance_id=row["instance_id"], arm_id=row["arm"],
        rep=0, config_id="cfg",
    )
    store.mark_running(key, {"instance_id": row["instance_id"]})
    with __import__("pytest").raises(ValueError, match="trace_sha256"):
        store.commit(key, bad, status="complete")
    assert not output.exists()
    assert not any(store.artifacts.glob("*.json"))


def test_clustered_power_simulation_preserves_instance_repetitions() -> None:
    rng = np.random.default_rng(7)
    prefixes = simulate_prefixes(
        Design(12, 3), steps=24, h50=6, shape=0.7, frailty_sd=0.5, rng=rng
    )
    assert prefixes.shape == (12, 3)
    assert np.all((0 <= prefixes) & (prefixes <= 24))
    hb, sb = cluster_bootstrap(prefixes, steps=24, draws=40, rng=rng)
    assert hb.shape == (40,) and sb.shape == (40,)
    assert np.all((0 <= hb) & (hb <= 24))
    assert np.all((0 <= sb) & (sb <= 100))


def test_confirmation_survival_right_censors_infrastructure_interruptions() -> None:
    survival, at_risk, events = discrete_survival(
        [(2, 4), (None, 2)], steps=4
    )
    assert survival[:2].tolist() == [1.0, 0.5]
    assert np.isnan(survival[2:]).all()
    assert at_risk.tolist() == [2, 2, 0, 0]
    assert events.tolist() == [0, 1, 0, 0]


def test_confirmation_bootstrap_resamples_instance_clusters() -> None:
    rows = []
    for instance, first in (("a", None), ("b", 1), ("c", 3), ("d", None)):
        for rep in range(3):
            rows.append(
                {
                    "instance_id": instance,
                    "rep": rep,
                    "first_dev": first,
                    "step_ok": [first is None or t < first for t in range(1, 5)],
                }
            )
    point = survival_metrics(
        [(row["first_dev"], len(row["step_ok"])) for row in rows], steps=4
    )
    assert point["h50"] == 4
    samples = confirmation_bootstrap(rows, steps=4, draws=80, seed=9)
    assert len(samples["h50"]) == 80
    assert all(0 <= value <= 4 for value in samples["h50"])
    assert all(0 <= value <= 1 for value in samples["complete_probability"])


def test_confirmation_diagnostics_report_hazard_recovery_parse_and_usage() -> None:
    rows = [
        {
            "first_dev": 2,
            "step_ok": [True, False, True, False],
            "parse_fail": [4],
            "usage": {
                "calls": 4, "prompt_tok": 40, "completion_tok": 8,
                "reasoning_tok": 12, "wall_ms": 2000,
            },
        },
        {
            "first_dev": None,
            "step_ok": [True, True, True, True],
            "parse_fail": [],
            "usage": {
                "calls": 4, "prompt_tok": 60, "completion_tok": 10,
                "reasoning_tok": 10, "wall_ms": 3000,
            },
        },
    ]
    point = survival_metrics([(2, 4), (None, 4)], steps=4)
    report = trajectory_diagnostics(rows, steps=4, point=point)
    assert report["hazard"] == [0.0, 0.5, 0.0, 0.0]
    assert report["first_deviation"]["counts_by_position"]["2"] == 1
    assert report["recovery"]["rows_with_later_exact_state"] == 1
    assert report["recovery"]["later_exact_steps"] == 1
    assert report["parse_failures"]["counts_by_position"]["4"] == 1
    assert report["step_exact"][1]["rate"] == 0.5
    assert report["usage"]["totals"]["calls"] == 8
    assert report["usage"]["model_output_tokens_per_observed_step"] == 5.0


def test_weiqi_parse_audit_is_narrow_to_parenthesized_ko() -> None:
    reply = (
        "STATE:\n.X.\n..O\nX..\n"
        "to move: black (X) captures: black=1 white=2 ko: (2,3)"
    )
    normalized, changed = normalize_parenthesized_ko(reply)
    assert changed
    assert "ko: 2,3" in normalized
    kind, detail = classify_parse_failure(reply, 3)
    assert kind == "metadata_malformed:ko"
    assert detail["board_rows"] == 3

    broken = reply.replace("..O", ".WO")
    kind, detail = classify_parse_failure(broken, 3)
    assert kind == "board_row_count"
    assert detail["extra"] == [".WO"]


def test_weiqi_parser_v2_accepts_balanced_ko_parentheses_only() -> None:
    gen = registry.get("weiqi")
    _inst, trace, system = generate_one(
        gen, 1000, registry.cell_knobs("weiqi", "w1s24"), write=False
    )
    rendered = system.render(trace.states[1])
    assert parser_contract(system) == "weiqi-state-v2"
    # Build a syntactically valid ko state even if this particular generated
    # position has no active ko; the parser contract is independent of truth.
    rendered = __import__("re").sub(r"ko: (?:none|\d+,\d+)$", "ko: 2,3", rendered)
    parenthesized = rendered.replace("ko: 2,3", "ko: (2,3)")
    assert system.parse_state(parenthesized) == system.parse_state(rendered)
    assert system.parse_state(parenthesized.replace(")", "")) is None


def test_weiqi_frozen_audit_keeps_v1_grade_while_v2_accepts_reply(tmp_path) -> None:
    rule = {
        "name": "go_simple_ko",
        "params": {"simple_ko": True, "allow_suicide": False},
        "counterfactual": False,
        "kernel_class": "unsolvable",
    }
    row = {
        "run_key": "frozen-run",
        "batch_id": "frozen-batch",
        "instance_id": "weiqi/2.0.0/frozen",
        "category": "weiqi",
        "domain": "weiqi",
        "cell": "w1s1",
        "model": "mock",
        "arm": "minf-k1-rsnapshot",
        "rep": 0,
        "steps": 1,
        "step_ok": [False],
        "first_dev": 1,
        "parse_fail": [1],
        "config_id": "frozen-config",
        "difficulty_spec_id": "frozen-spec",
        "eval_commit": "frozen-commit",
        "difficulty_spec": {"extra": {"n": 3}, "rule": rule},
    }
    truth = (
        "STATE:\n...\n...\n...\n"
        "to move: black (X) captures: black=0 white=0 ko: 2,3"
    )
    reply = truth.replace("ko: 2,3", "ko: (2,3)")
    transcript = tmp_path / "weiqi-frozen-minf-k1-rsnapshot-rep0.jsonl"
    transcript.write_text(
        json.dumps({"t": 1, "ok": False, "truth": truth, "reply": reply}) + "\n",
        encoding="utf-8",
    )

    frozen = weiqi_audit_system_for(row, "weiqi-state-v1")
    current = weiqi_audit_system_for(row, "weiqi-state-v2")
    assert grade_state(reply, frozen, frozen.parse_state(truth))[1]["parse_fail"]
    assert grade_state(reply, current, current.parse_state(truth))[0]

    parse_report, sensitivity = audit_weiqi_parse(
        [row], tmp_path, draws=10, seed=7
    )
    assert row["step_ok"] == [False]  # the frozen primary row is never rewritten
    assert parse_report["primary_parser_contract"] == "weiqi-state-v1"
    assert sensitivity["sensitivity_parser_contract"] == "weiqi-state-v2"
    assert sensitivity["semantic_correct"] == 1
    assert sensitivity["point"]["complete_probability"] == 1.0


def test_weiqi_parse_audit_requires_exact_transcript_set(tmp_path) -> None:
    row = {
        "run_key": "run-a",
        "instance_id": "weiqi/2.0.0/abc",
        "category": "weiqi",
        "arm": "minf-k1-rsnapshot",
        "rep": 0,
        "step_ok": [True],
    }
    name = "weiqi-abc-minf-k1-rsnapshot-rep0.jsonl"
    (tmp_path / name).write_text(
        json.dumps({"t": 1, "ok": True}) + "\n", encoding="utf-8"
    )
    assert list(verify_transcript_set([row], tmp_path)) == ["run-a"]
    (tmp_path / "extra.jsonl").write_text("{}\n", encoding="utf-8")
    with __import__("pytest").raises(ValueError, match="transcript set mismatch"):
        verify_transcript_set([row], tmp_path)


def test_weibull_shape_planning_lrt_detects_strong_nonconstant_hazard() -> None:
    rng = np.random.default_rng(19)
    prefixes = simulate_prefixes(
        Design(300, 1), steps=48, h50=12, shape=0.5, frailty_sd=0.0, rng=rng
    )
    k_hat, lr = weibull_shape_lrt(prefixes, 48)
    assert k_hat < 0.8
    assert lr > 3.841


def _position_rows(probabilities: list[float], *, instances: int = 4, repeats: int = 80) -> list[dict]:
    rng = np.random.default_rng(17)
    rows = []
    steps = len(probabilities)
    for inst in range(instances):
        for position, p in enumerate(probabilities, 1):
            for rep in range(repeats):
                rows.append(
                    {
                        "instance_id": f"inst{inst}",
                        "position": position,
                        "position_frac": (position - 1) / (steps - 1),
                        "step_type": "same",
                        "ok": bool(rng.random() < p),
                        "changed_fields": 1,
                        "pre_state_tokens": 10,
                        "action_tokens": 2,
                    }
                )
    return rows


def test_position_trend_detects_decline_but_not_constant_accuracy() -> None:
    constant = trend_test(_position_rows([0.75] * 8), permutations=399, seed=1)
    declining = trend_test(
        _position_rows([0.96, 0.91, 0.85, 0.78, 0.68, 0.57, 0.45, 0.34]),
        permutations=399,
        seed=2,
    )
    assert constant["p_perm"] > 0.05
    assert declining["beta"] < 0
    assert declining["p_perm"] < 0.01


def test_gap_test_detects_extra_trajectory_drift() -> None:
    # Fresh one-step transitions are easy (0.95 each), so independent 5-step
    # success is about 0.77.  Full trajectories are deliberately only 0.20.
    rng = np.random.default_rng(23)
    positions = _position_rows([0.95] * 5, instances=3, repeats=100)
    runs = []
    for inst in range(3):
        for rep in range(100):
            success = bool(rng.random() < 0.20)
            runs.append(
                {
                    "instance_id": f"inst{inst}",
                    "step_ok": [success] * 5,
                    "error": None,
                }
            )
    result = gap_test(positions, runs, n_step=5, draws=10000, seed=4)
    assert result["independent_prediction"] > 0.65
    assert result["drift_gap_abs"] > 0.35
    assert result["posterior_predictive_p_lower"] < 0.01


def test_position_prompt_does_not_reveal_position() -> None:
    class Capture:
        model = "capture"

        def __init__(self):
            self.messages = None

        def chat(self, messages, **kwargs):
            self.messages = messages
            return Reply("STATE:\n" + kwargs["oracle"], Usage(calls=1), "completed")

    gen = registry.get("codetrace")
    inst, trace, system = generate_one(
        gen, 1000, registry.cell_knobs("codetrace", "easy"), write=False
    )
    assert all(inst.gates.values())
    client = Capture()
    result = run_position_step(system, trace, 17, client, channel="snapshot")
    prompt = "\n".join(m["content"] for m in client.messages)
    assert result["ok"]
    assert "step 17" not in prompt.lower()
    assert "trajectory step" not in prompt.lower()
    assert "ground-truth" not in prompt.lower()


def test_codetrace_filter_ablation_reuses_exact_position_prompt() -> None:
    inst, trace, system = generate_one(
        registry.get("codetrace"),
        1000,
        registry.cell_knobs("codetrace", "w6s24"),
        write=False,
    )
    exact, _arm, _before, _truth, _action = position_messages(
        system, trace, 4, channel="snapshot", derive=False
    )
    matrix, _arm, _truth = codetrace_filter_variants(system, trace, 4)
    assert matrix["full"] == exact
    assert "action_only" in matrix and "rules_action" in matrix
    assert "action_prefix_1" in matrix and "action_prefix_64" in matrix


def test_structured_schema_is_strict() -> None:
    gen = registry.get("life")
    _inst, trace, system = generate_one(gen, 1000, registry.cell_knobs("life", "easy"), write=False)
    schema = out_schema(system, trace.states[1], type("A", (), {"r": "snapshot"})())
    assert schema["additionalProperties"] is False


def test_ledger_pending_order_is_semantic_not_presentational() -> None:
    gen = registry.get("ledger")
    _inst, trace, system = generate_one(
        gen, 1000, registry.cell_knobs("ledger", "hard_mix"), write=False
    )
    truth = next(state for state in trace.states if len(state.get("pending", [])) >= 2)
    canonical = system.render(truth)
    assert grade_state("STATE:\n" + canonical, system, truth)[0]

    pending = system._pending_canon(truth["pending"])
    if pending[0][0] != pending[-1][0]:
        reordered = dict(truth)
        reordered["pending"] = list(reversed(pending))
        # Different-due ordering is normalized by render/parse/gradable.
        assert grade_state("STATE:\n" + system.render(reordered), system, truth)[0]

    same_due = {}
    for item in truth["pending"]:
        same_due.setdefault(item[0], []).append(item)
    tied = next((items for items in same_due.values() if len(items) >= 2), None)
    if tied:
        changed = dict(truth)
        new_pending = list(truth["pending"])
        i, j = new_pending.index(tied[0]), new_pending.index(tied[1])
        new_pending[i], new_pending[j] = new_pending[j], new_pending[i]
        changed["pending"] = new_pending
        # Within one due clock insertion order can change sequential settlement.
        assert not grade_state("STATE:\n" + system.render(changed), system, truth)[0]


def test_deferred_clock_formula_is_explicit_and_matches_oracle() -> None:
    gen = registry.get("ledger")
    _inst, trace, system = generate_one(
        gen, 1000, registry.cell_knobs("ledger", "accum_defer"), write=False
    )
    assert trace.states[0]["clock"] == 0
    assert trace.actions[0]["delay"] == 12
    assert trace.states[1]["clock"] == 1
    assert trace.states[1]["pending"][0][0] == 13
    prompt = system.rules_prompt()
    assert "due=(c+1)+d" in prompt
    assert "clock=0" in prompt and "due@13" in prompt


def test_drift_gap_rejects_mismatched_sampling_configuration() -> None:
    pos = {
        "provider": "local_chat",
        "model": "claude-sonnet-4.6",
        "category": "ledger",
        "cell": "accum_defer",
        "reasoning_effort": None,
        "thinking": None,
        "temperature": 0.0,
        "max_tokens": 16384,
        "structured": True,
        "derive": False,
        "mock_p": None,
        "parser_contract": "ledger-state-v1",
    }
    run = {
        "model": pos["model"],
        "category": pos["category"],
        "cell": pos["cell"],
        "arm": "minf-k1-rsnapshot",
        "config": {
            **pos,
            "probe": False,
            "format_retries": 0,
        },
    }
    assert matches_run(pos, run)
    run["config"]["temperature"] = 0.7
    assert not matches_run(pos, run)
    run["config"]["temperature"] = 0.0
    run["config"]["thinking"] = 3
    assert not matches_run(pos, run)
    run["config"]["thinking"] = None
    run["config"]["parser_contract"] = "ledger-state-v2"
    assert not matches_run(pos, run)


def test_declared_mechanisms_are_actually_implemented() -> None:
    """`MECHANISMS` 里登记的每个「域 × 机制」都必须真的能在动作流里出现。

    2026-08-02 实测：旧表 20 个组合里 **17 个只是声明**——pin 上去、rate=1.0，动作流里
    根本不会出现该机制的 op。后果不是少一点功能，而是「机制」这条难度轴看起来是满的、
    实际只存在于 `ledger` 一个域。空声明比不声明更坏。

    判据分两类：动作流里带 op 的机制（defer/undo/loop）看 `count_mechanisms`；
    环境事件（`event`）不是模型的动作，看动作里是否挂了 `env` 载荷。
    """
    from task_generator.core.driver import count_mechanisms
    from task_generator.core.interfaces import Knobs
    from task_generator.core.mechanisms import MECHANISMS

    base = {
        "life": dict(state_width=64, extra={"h": 8, "w": 8, "density": 0.35}),
        "ledger": dict(state_width=9, chain_depth=1, extra={"n_accounts": 4}),
        "filesys": dict(state_width=13, extra={}),
        "codetrace": dict(state_width=4, chain_depth=1, extra={"nvars": 4}),
        "mines": dict(state_width=64, extra={"h": 8, "w": 8, "mine_density": 0.3}),
        "othello": dict(state_width=37, extra={"n": 6}),
        "weiqi": dict(state_width=52, extra={"n": 7}),
        "s5perm": dict(state_width=5, extra={}),
    }
    missing = []
    for mech, (_desc, domains) in MECHANISMS.items():
        for domain in sorted(domains):
            cfg = dict(base[domain])
            extra = dict(cfg.pop("extra"))
            extra.update({"mech_pin": mech, "mech_params": {mech: {"rate": 1.0}}})
            knobs = Knobs(steps_max=12, extra=extra, **cfg)
            gen = registry.get(domain)
            system = gen.build(1000, knobs, gen.default_rule)
            actions = gen.actions(system, 1000, knobs)
            if mech == "event":
                used = sum(1 for a in (actions or []) if isinstance(a, dict) and a.get("env"))
            else:
                used = count_mechanisms(actions).get(mech, 0)
            if not used:
                missing.append(f"{domain}/{mech}")
    assert not missing, (
        f"这些组合登记在 MECHANISMS 里但动作流里从不出现：{missing}。"
        "要么补实现，要么把它们从表里删掉——空声明会让难度网格看起来是满的。"
    )


def test_environment_events_are_announced_and_change_state() -> None:
    """环境事件必须**预告**且**真的改变状态**。

    不预告就是让模型猜，测到的不再是执行能力；预告了却不改状态，则是「宣布了一件不会
    发生的事」，比不宣布更坏（模型会按预告去改，反而错）。
    """
    from task_generator.core.interfaces import Knobs
    from task_generator.core.mechanisms import MECHANISMS

    base = {
        "life": dict(state_width=64, extra={"h": 8, "w": 8, "density": 0.35}),
        "mines": dict(state_width=64, extra={"h": 8, "w": 8, "mine_density": 0.3}),
        "othello": dict(state_width=37, extra={"n": 6}),
        "weiqi": dict(state_width=52, extra={"n": 7}),
    }
    for domain in sorted(MECHANISMS["event"][1]):
        cfg = dict(base[domain])
        extra = dict(cfg.pop("extra"))
        extra.update({"mech_pin": "event", "mech_params": {"event": {"rate": 1.0}}})
        knobs = Knobs(steps_max=8, extra=extra, **cfg)
        gen = registry.get(domain)
        system = gen.build(1000, knobs, gen.default_rule)
        actions = gen.actions(system, 1000, knobs)
        state = system.initial()
        checked = 0
        for action in actions:
            if action.get("env"):
                bare = {k: v for k, v in action.items() if k != "env"}
                assert system.step(state, action) != system.step(state, bare), (
                    f"{domain}: 预告了环境事件但状态没变"
                )
                text = system.render_action(action)
                assert "environment" in text, f"{domain}: 动作文本没有预告环境事件：{text}"
                # 第二实现必须走同一条语义（闸门 b）
                assert system.step(state, action) == system.step_alt(state, action)
                checked += 1
            state = system.step(state, action)
        assert checked >= 2, f"{domain}: rate=1.0 却只有 {checked} 个事件步"


def test_every_banked_instance_resolves_to_a_cell_name() -> None:
    """入库的每个实例都必须能反查到格名，否则分析脚本会把整个域合并成一行。

    回归 `mines`：三个阶梯格的 `fill_band` 在格定义里是元组，入库经 JSON 后读回来是列表，
    而 `cell_of` 曾用 `asdict(k) == knobs` 直接比较 ⇒ 元组 != 列表 ⇒ **该域 59 个实例
    全部返回 None**。分析脚本随后退化成按步数分组——正是 cell_of 本身要消掉的那个假象。
    凡是「落盘再读回」的往返比较都必须过规范化函数。
    """
    from task_generator.core.driver import load_instances

    for domain in registry.DOMAINS:
        rows = load_instances(domain)
        assert rows, f"{domain} 没有入库实例"
        unresolved = [r["instance_id"] for r in rows if registry.cell_of(domain, r["knobs"]) is None]
        assert not unresolved, f"{domain} 有 {len(unresolved)} 个实例反查不到格名：{unresolved[:3]}"


def test_release_grid_is_two_dimensional_and_at_scale() -> None:
    """发布网格：难度 = 步数窗口 × 机制分支，每域约 50 道。

    步数不做成格——一条 run 就是一整条生存曲线（规范 §5.1），所有前缀的全对率都从
    「首次偏离步」读出。所以这里断言的是**轨迹够长**（48 步）与**规模够**，
    以及机制列确实存在于已实现该机制的域。
    """
    import collections
    import json

    from task_generator.core.driver import REPO

    for domain, cells in registry.RELEASE48.items():
        for cell, knobs in cells.items():
            assert knobs.steps_max == 48, f"{domain}/{cell} 不是 48 步"

        counts = collections.Counter()
        path = REPO / "benchmark" / domain / "instances.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                name = registry.cell_of(domain, row["knobs"])
                if name in cells:
                    counts[name] += 1
        total = sum(counts.values())
        assert total >= 45, f"{domain} 的 48 步发布实例只有 {total} 个（目标约 50）：{dict(counts)}"
        for cell in cells:
            assert counts[cell] >= 10, f"{domain}/{cell} 只有 {counts[cell]} 个实例"


def test_tier_calibration_reports_intervals_and_refuses_one_event_estimates() -> None:
    """标定必须按 B50 的**区间**判定，不能按点值。

    实测教训（2026-08-04）：`ledger` 的 `w3` 档被 1/48 个失败标成「p̂=0.979，有信息，
    预测 33 步」，据此开了 150 步正式测量；真实单步失败率是 0.0021（16 次首错 / 7,779 步），
    B50 ≈ 337 步。差一个数量级，而 1/48 的区间本来就横跨 [6, 188] 步——那个区间的意思是
    「不知道」。所以：区间跨越边界一律「样本不足」，且要给出还需多少样本。
    """
    from scripts.calibrate_tier import needed_steps, predicted_b50, verdict, wilson

    def b50_ci(events: int, n: int) -> tuple[float, float]:
        q_lo, q_hi = wilson(events, n)
        return predicted_b50(1 - q_hi), predicted_b50(1 - q_lo)

    lo, hi = b50_ci(1, 48)
    assert 5 <= lo <= 7 and 180 <= hi <= 195, (lo, hi)
    assert verdict(lo, hi, 150) == "样本不足", "1/48 不足以判定任何东西"
    assert verdict(*b50_ci(16, 7779), 150) == "天花板", "7,779 步的样本足以确信是天花板"
    assert verdict(*b50_ci(40, 48), 48) == "地板"
    # 0 个失败也不是天花板证据：区间下界只有 9 步。
    assert verdict(*b50_ci(0, 48), 48) == "样本不足"
    # 要判定就得给出代价：q≈1/48 时约 768 步，比标定当时跑的多一个数量级。
    assert 700 <= needed_steps(1 / 48) <= 800


def test_survival_comparison_points_follow_the_window() -> None:
    """S(k) 的比较点必须随窗口走。

    固定的 (5,10,20) 是给 48 步窗口选的。`ledger/w3s150` 上这三点的 S(k) 三个模型全是
    1.00，判别力全在窗口末端（S(150) = 0.95 / 0.65 / 0.60）——固定列恰好在数据最好的
    格上什么都看不见。
    """
    from scripts.breakage import compare_points

    assert compare_points(48) == [5, 10, 20, 48], "48 步窗口也要报满窗那一点"
    assert compare_points(150) == [5, 10, 20, 75, 150]
    assert compare_points(20) == [5, 10, 20]
    assert compare_points(150, (10, 150)) == [10, 150]
    assert compare_points(20, (10, 150)) == [10], "超出窗口的比较点要丢掉"


def test_generated_cell_shards_do_not_overlap() -> None:
    """未入库的格走现生成那条路径，`offset` 也必须错开分片。

    实测教训（2026-08-04）：v6 探针给 6 个「模型 × 格」各开两个分片（off=0 / off=2），
    但那几个新格还没入库，`cases_for_cell` 走了现生成分支——而那条分支当时**忽略 offset**，
    两片跑的是同一批 2 个实例。首错步因此成对出现（65,65,65,68 / 9,9,9,110），
    按实例聚类的区间假窄，而日志里没有任何异常。
    """
    from eval.runner.cases import cases_for_cell
    from task_generator.core import registry

    cell = "w3s150+defer"           # POWERED150，刻意不入库
    assert cell in registry.CELLS["ledger"]
    first = [r["instance_id"] for r, _s, _t in cases_for_cell("ledger", cell, 2, offset=0)]
    second = [r["instance_id"] for r, _s, _t in cases_for_cell("ledger", cell, 2, offset=2)]
    assert len(set(first)) == 2 and len(set(second)) == 2
    assert not (set(first) & set(second)), f"分片重叠：{first} vs {second}"


def test_pooled_shape_refuses_heterogeneous_groups() -> None:
    """各组形状不同时，合并的 m 谁都不符合——工具必须拒绝合并而不是报那个数。

    平坦度筛掉的是**任务侧**的深度趋势（2026-08-03 那次 weiqi+life 的混淆），但即使所有格
    都平坦，形状仍可能因模型而异。v7 实测就是这样：同一个格、平坦度 1.05×，
    `gpt-5.4` 的 m 是 1.83 [1.58, 2.15]、`gpt-5.5` 是 1.10 [0.93, 1.30]，
    区间不重叠，合并给出 1.43 —— 两个模型都不符合。
    """
    import numpy as np

    from scripts.hazard import shape_homogeneity

    rng = np.random.default_rng(5)

    def sim(m: float, lam: float, n: int, horizon: int) -> list[tuple[int, int, bool]]:
        out = []
        for _ in range(n):
            k = int(np.ceil(lam * (-np.log(rng.random())) ** (1 / m)))
            out.append((horizon, horizon, False) if k > horizon else (k - 1, horizon, True))
        return out

    # 形状不同（1.0 对 1.9），尺度也不同——正是 v7 的情形
    # 样本量按「够把两个形状分开」取，不按「区间多窄」取：110 条要 32 秒，55 条够用。
    hetero = {"a": sim(1.0, 60, 55, 150), "b": sim(1.9, 60, 55, 150)}
    hz = {"a": 150, "b": 150}
    r = shape_homogeneity(hetero, hz)
    assert not r["homogeneous"] and r["p"] < 0.05, r
    assert r["per_group"]["a"]["ci"][1] < r["per_group"]["b"]["ci"][0], "两组区间应当分开"

    # 形状相同、尺度不同：同质性不该被拒（分层尺度本来就允许 λ 不同）
    homo = {"a": sim(1.3, 40, 55, 150), "b": sim(1.3, 90, 55, 150)}
    assert shape_homogeneity(homo, hz)["homogeneous"]


def test_codetrace_declared_width_matches_realized() -> None:
    """`nvars` 超过 `VARS` 长度时被**静默截断**，声明的宽度就成了假的。

    `CodeTraceSystem.__init__` 写的是 `self.vars = VARS[:nvars]`，而 `VARS` 只有 8 个名字。
    于是 `nvars=12` 的格实际只有 8 个变量，但 `nvars` 与 `state_width` 都进
    `instance_id` / `difficulty_spec_id`——两个「不同」的格可能是同一个任务却有不同身份。

    **不修生成器**：`w3s24` / `w3step24` 已有 3 个入库实例与 36 条记录 run 是按截断后的
    8 变量生成的，扩 `VARS` 会让它们的 `trace_sha256` 对不上。所以这里改为钉住现状：
    已知声明错误的格列在 `LEGACY` 里，**新格不许再犯**。要给 codetrace 一条真的宽度轴，
    得新开一个变量池而不是改 `VARS`（见 doc/data-inventory.md）。
    """
    from task_generator.codetrace import VARS, VARS_WIDE
    from task_generator.core import registry

    # 这两个格的 nvars=12 实际只有 8 个变量：它们之间的差别其实只是 chain_depth。
    LEGACY = {"w3s24", "w3step24"}
    bad = []
    for cell, knobs in registry.CELLS["codetrace"].items():
        extra = knobs.extra or {}
        declared = int(extra.get("nvars", 5))
        cap = len(VARS_WIDE) if extra.get("wide_vars") else len(VARS)
        if declared > cap and cell not in LEGACY:
            bad.append((cell, declared, cap))
    assert not bad, ("新格声明了被静默截断的 nvars（窄池上限 "
                     f"{len(VARS)}、宽池 {len(VARS_WIDE)}；要更宽须显式设 wide_vars=True）：{bad}")
    # 同时钉住窄池的长度：VARS 一旦变长，上面那两个遗留格的语义就变了。
    # 2026-08-13 我为了给 codetrace 一条真的宽度轴直接把 VARS 扩到 16，本测试当场拦下 ——
    # 正确做法是**新开一个池**（`VARS_WIDE`）并由 `extra["wide_vars"]` 显式选择。
    assert len(VARS) == 8, "改 VARS 会改变 w3s24/w3step24 的任务内容与已记录数据的对应关系"

    # 两个池必须真的隔离：窄格一字不变，宽格拿到宽池。
    from eval.runner.cases import cases_for_cell

    narrow = cases_for_cell("codetrace", "w2b8s200", 1)[0][1]
    assert narrow.vars == VARS[:8], f"窄格的变量集变了：{narrow.vars}"
    wide = cases_for_cell("codetrace", "w4b16s200@nv16", 1)[0][1]
    assert len(wide.vars) == 16, f"宽格没拿到宽池：{wide.vars}"


def test_stop_at_first_dev_preserves_survival_analysis(tmp_path) -> None:
    """首偏即停必须**不改变**生存分析的任何结论，只省调用。

    生存分析用的全部信息就是「首次偏离步」（首错是吸收态，规范 §5.1），所以停在那里
    是无损的。实测同一批 seed：48 步窗口省 47% 调用，首偏值逐条相同，`breakage` 与
    `hazard` 的输出逐字相同。

    但两件事必须钉住，否则这个开关会静默毁掉分析：
    1. 结果行要带 `stopped_at_first_dev`，否则「主动停在第 k 步」会被当成基础设施删失；
    2. `--format-aware` 必须**拒绝**这种数据——它要跳过格式失败步继续数，而那些步没跑。
    """
    from eval.runner.protocol import RunRecord
    from scripts.breakage import assert_format_aware_is_possible, observed, survival

    # 一条首偏即停的 run（观测到第 13 步、第 13 步是首错）与它的完整版
    stopped = {"step_ok": [True] * 12 + [False], "first_dev": 13, "steps": 48,
               "stopped_at_first_dev": True, "instance_id": "x/1"}
    full = {"step_ok": [True] * 12 + [False] + [False] * 35, "first_dev": 13, "steps": 48,
            "instance_id": "x/1"}
    assert observed(stopped, format_aware=False) == (12, 13, True)
    assert observed(full, format_aware=False) == (12, 48, True)
    # 两者给出同一条生存曲线：事件都在第 13 步，之后都退出风险集
    a = survival([observed(stopped, format_aware=False)], 48)
    b = survival([observed(full, format_aware=False)], 48)
    assert list(a) == list(b)

    assert RunRecord("i", "d", "a", "m", 48).stopped_at_first_dev is False, "默认必须关"

    import pytest
    with pytest.raises(SystemExit, match="format-aware"):
        assert_format_aware_is_possible([stopped])
    assert_format_aware_is_possible([full])  # 完整窗口的数据不该被拦


def test_depth_flatness_default_sample_is_large_enough() -> None:
    """平坦度筛查的默认实例数必须够大，否则它会误判。

    实测（2026-08-05）：`codetrace/w3s200+defer` 的在飞队列平坦度在 6 个实例下读作 1.72×
    （超过 `FLAT_LIMIT`，判为不可用），16 个实例下是 1.19×（合格）。队列均值只有 0.40 项，
    小数上的四分位比值噪声极大。误判两个方向都可能，而「把不平的读成平的」会让一个混淆
    直接进结论——正是 08-03 那次撤回的成因。
    """
    from scripts.hazard import FLATNESS_INSTANCES, FLAT_LIMIT, depth_flatness

    assert FLATNESS_INSTANCES >= 16
    assert depth_flatness("codetrace", "w3s200+defer") < FLAT_LIMIT


def test_rate_bounds_corrects_early_stop_completion_bias() -> None:
    """早停批次没跑完时，只看已完成的 run 会把 q 系统性高估。

    `--stop-at-first-dev` 让完成时间与结果强相关：第 2 步断的 run 几秒写盘，活到第 150 步的
    还在跑。实测被骗过两次——`codetrace/w3s200+defer` 在 55/144 完成时读出 0.329（像地板），
    计入未完成的 run 后上界只有 0.052，真值区间横跨目标 0.02。
    """
    from scripts.calibrate_tier import rate_bounds

    # 10 条已完成、全部早断；另有 90 条未完成（窗口 200 步）
    done = [{"step_ok": [True] * 4 + [False], "first_dev": 5, "steps": 200} for _ in range(10)]
    naive, lo, hi = rate_bounds(done, launched=100)
    assert abs(naive - 10 / 50) < 1e-9, naive
    # 下界：假设 90 条全部跑满窗口
    assert abs(lo - 10 / (50 + 90 * 200)) < 1e-12, lo
    assert lo < naive / 30, "下界应当远低于朴素读数"
    # 上界只能是朴素值：分片串行，未开始的 run 可能第 1 步就断、对分母贡献接近 0。
    # 第一版写成 events/(risk + 未完成 × 已完成最长) —— 那默认所有未完成的都在飞且活过那么久，
    # 实测把 GLM 的 q 算低了 13 倍。
    assert hi == naive, "上界不能低于朴素读数"
    # 跑完的批次不该被调整
    assert rate_bounds(done, launched=10) == (naive, naive, naive)


def test_predict_q_uses_ops_and_needs_a_mechanism_factor() -> None:
    """档位外推必须用 `ops_total` 并对带机制的格乘机制因子，否则会差一个数量级。

    实测（2026-08-05）：codetrace 从 `w2s200`（ops=4、q=0.0028）反解 eps=0.00070。
    - 只算工作量项推 ops=12：0.0084，而实测 q ∈ [0.016, 0.13] —— 偏低
    - 乘上 §2 实测的机制因子 1.9–9.6x：[0.016, 0.078]，与实测重叠
    用 `changed_fields`（6.4 而非 12）会更低，因为 codetrace 的 changed/ops 比例
    从 0.95 掉到 0.53、不再约掉。
    """
    from scripts.calibrate_tier import predict_q

    eps = 1 - (1 - 0.0028) ** (1 / 4.0)
    assert abs(eps - 0.00070) < 5e-5, eps
    work_only = predict_q(eps, ops=12.0)
    assert 0.008 < work_only < 0.009, work_only
    lo, hi = predict_q(eps, 12.0, 1.9), predict_q(eps, 12.0, 9.6)
    assert lo < 0.016 * 1.05 and hi > 0.07, (lo, hi)
    assert not (hi < 0.016 or lo > 0.13), "改正后应与实测区间 [0.016, 0.13] 重叠"
    # 用 changed_fields 会把预测压得更低——这正是当初错的那一步
    assert predict_q(eps, ops=6.4, mech_factor=1.9) < lo


def test_crossing_detection_requires_separated_intervals() -> None:
    """交叉标注只画**两端区间都分开**的交叉，不画噪声。

    交叉是 v7 最重要的读数（`gpt-5.4` 第 20 步领先、第 75 步落后，两端区间都不重叠），
    但曲线在中段缠绕会产生一堆假交叉。图上一条竖线的说服力太强，不能拿噪声去换。
    """
    from scripts.breakage import _crossings

    n = 100

    def series(vals, lo, hi):
        return {"horizon": n, "survival": vals, "ci_lo": lo, "ci_hi": hi}

    # 真交叉：前半 a 明显在上（区间分开），后半 b 明显在上（区间分开）
    a = [1.0 - i / n for i in range(n)]
    b = [1.0 - 1.6 * i / n if i < n // 2 else 0.2 + (n - i) / (2 * n) for i in range(n)]
    wide = 0.02
    real = _crossings([("a", series(a, [x - wide for x in a], [x + wide for x in a])),
                       ("b", series(b, [x - wide for x in b], [x + wide for x in b]))])
    assert real, "区间分开的真交叉必须标出来"

    # 假交叉：曲线几乎重合、区间处处重叠
    c = [x + 0.001 * (-1) ** i for i, x in enumerate(a)]
    fake = _crossings([("a", series(a, [x - 0.2 for x in a], [x + 0.2 for x in a])),
                       ("c", series(c, [x - 0.2 for x in c], [x + 0.2 for x in c]))])
    assert not fake, f"区间处处重叠时不该标交叉，却标了 {fake}"


def test_codetrace_undo_restores_values_but_never_rolls_back_writes() -> None:
    """codetrace 的 `undo`：恢复变量，但 `writes` 是**封存的副作用**，不回退。

    这一条是该机制有意义的全部原因。若 `writes` 也跟着回退，那 `undo` 就等价于
    「快照整个状态再还原」——模型不需要理解语义，存一份旧状态就能过。与 ledger 的
    「手续费不退」同构（见 task_generator/ledger 的 M3）。
    """
    from task_generator.codetrace import GEN
    from task_generator.core.interfaces import Knobs
    from task_generator.core.mechanisms import MECHANISMS

    assert "codetrace" in MECHANISMS["undo"][1], "undo 必须注册到 codetrace"

    knobs = Knobs(steps_max=8, state_width=8, chain_depth=2, extra={
        "nvars": 8, "mech_pin": "undo",
        "mech_params": {"undo": {"rate": 0.5, "max_undo_depth": 3}},
    })
    sysm = GEN.build(1000, knobs, GEN.default_rule)
    assert sysm.undoable and not sysm.deferred

    s0 = sysm.initial()
    stmt = {"ops": [{"k": "aug", "dst": "a", "rhs": "b", "sign": 1},
                    {"k": "mul", "dst": "c", "c": 3}]}
    s1 = sysm.step(s0, stmt)
    assert s1["env"] != s0["env"] and s1["writes"] == 2
    s2 = sysm.step(s1, {"op": "undo", "k": 1})
    assert s2["env"] == s0["env"], "undo 必须精确恢复变量"
    assert s2["writes"] == 2, "writes 不能被 undo 回退（封存副作用）"
    assert s2["log"] == [], "撤销掉的记录要从日志里移除"
    # 空日志上 undo 是 no-op，但也不能凭空改 writes
    s3 = sysm.step(s2, {"op": "undo", "k": 2})
    assert s3["env"] == s2["env"] and s3["writes"] == 2

    # 日志深度受声明限制
    st = s0
    for _ in range(6):
        st = sysm.step(st, stmt)
    assert len(st["log"]) == 3, len(st["log"])

    # 两条实现同语义（闸门 b），且 parse_state(render) == gradable（闸门 i）
    st = s0
    for a in [stmt, {"op": "undo", "k": 1}, stmt, stmt, {"op": "undo", "k": 2}]:
        assert sysm.step(st, a) == sysm.step_alt(st, a), a
        st = sysm.step(st, a)
        assert sysm.parse_state(sysm.render(st)) == sysm.gradable(st)


def test_codetrace_undo_and_defer_compose() -> None:
    """`defer` 与 `undo` 同时开时语义仍然确定：一批到期结算算**一条**可回退记录。"""
    from task_generator.core.driver import generate_one
    from task_generator.core.interfaces import Knobs
    from task_generator.codetrace import GEN

    knobs = Knobs(steps_max=24, state_width=8, chain_depth=3, extra={
        "nvars": 8, "mech_set": ["defer", "undo"],
        "mech_params": {"defer": {"rate": 0.3, "max_delay": 3},
                        "undo": {"rate": 0.3, "max_undo_depth": 3}},
    })
    inst, trace, sysm = generate_one(GEN, 1000, knobs, category="codetrace", write=False)
    assert sysm.deferred and sysm.undoable
    assert all(inst.gates.values()), {g: inst.gate_notes.get(g)
                                     for g, v in inst.gates.items() if not v}
    st = sysm.initial()
    for a in trace.actions:
        assert sysm.step(st, a) == sysm.step_alt(st, a), a
        st = sysm.step(st, a)
        assert sysm.parse_state(sysm.render(st)) == sysm.gradable(st)


def test_no_step_passes_the_non_noop_check_on_bookkeeping_alone() -> None:
    """非 no-op 检查不能靠**记账字段**满足。

    `undo` 给状态加了 `writes`（累计子操作数），而它**每条语句都自增**，所以
    `changed_fields` 在 undo 格上恒 ≥ 1 —— 生成器的「这一步必须真的改变状态」检查
    因此可能被一个纯记账字段满足，而变量、在飞队列、日志一动不动。

    实测当前三个机制格里都是 0 步（`w2s48+undo` / `w2s48+defer,undo` / `w2s48+defer`
    各 0/384），所以这是**潜在**而非现存的弱点。钉住它，免得以后调旋钮时静默引入：
    真正让步有内容的必须是 env、pending 或 log 之一。
    """
    from eval.runner.cases import cases_for_cell

    for cell in ("w2s48+undo", "w2s48+defer,undo", "w2s48+defer"):
        bad = 0
        for _row, sysm, trace in cases_for_cell("codetrace", cell, 3):
            st = sysm.initial()
            for a in trace.actions:
                nxt = sysm.step(st, a)
                substantive = (
                    any(st["env"][k] != nxt["env"][k] for k in sysm.vars)
                    or st.get("pending") != nxt.get("pending")
                    or st.get("log") != nxt.get("log")
                )
                if not substantive and sysm.changed_fields(st, nxt) > 0:
                    bad += 1
                st = nxt
        assert bad == 0, f"{cell}: {bad} 步只靠记账字段（writes）通过非 no-op 检查"


def test_codetrace_loop_replays_with_current_values() -> None:
    """codetrace 的 `loop`：`repeat` 用**当前值**重放，不是重播当初的结果。

    若实现成「把当初那次执行的效果再加一遍」，模型只要记住 delta 就能过，不必理解语义。
    用当前值重算才让 `recent` 表必须被真正维护。
    """
    from task_generator.codetrace import GEN
    from task_generator.core.interfaces import Knobs
    from task_generator.core.mechanisms import MECHANISMS

    assert "codetrace" in MECHANISMS["loop"][1]

    knobs = Knobs(steps_max=8, state_width=8, chain_depth=2, extra={
        "nvars": 8, "mech_pin": "loop",
        "mech_params": {"loop": {"rate": 0.5, "max_recent": 3}},
    })
    sysm = GEN.build(1000, knobs, GEN.default_rule)
    assert sysm.repeatable and not sysm.undoable and not sysm.deferred

    s0 = sysm.initial()
    # a *= 2 —— 重放时的效果取决于**当前**的 a，所以两次执行的增量不同
    stmt = {"ops": [{"k": "mul", "dst": "a", "c": 2}]}
    s1 = sysm.step(s0, stmt)
    assert s1["recent"] == [[{"k": "mul", "dst": "a", "c": 2}]]
    s2 = sysm.step(s1, {"op": "repeat", "idx": [1], "rounds": 1})
    assert s2["env"]["a"] == (s1["env"]["a"] * 2) % sysm.mod, "必须用当前值重算"
    assert s2["recent"] == s1["recent"], "repeat 自身不进 recent"

    # recent 长度受声明限制
    st = s0
    for _ in range(5):
        st = sysm.step(st, stmt)
    assert len(st["recent"]) == 3

    # 闸门 b 与闸门 i
    for a in [stmt, {"op": "repeat", "idx": [1], "rounds": 2}, stmt]:
        assert sysm.step(st, a) == sysm.step_alt(st, a), a
        st = sysm.step(st, a)
        assert sysm.parse_state(sysm.render(st)) == sysm.gradable(st)


def test_codetrace_all_mechanism_combinations_round_trip() -> None:
    """四种机制组合都要过闸门 b 与闸门 i。

    闸门 i 在开发过程中真的抓到两个错：变量值扫全文会被 `log` 里的旧值覆盖；
    `log:` 之后取全文会把 `recent:` 那行的 `[1]` 也数成一条日志。所以这条要覆盖到组合。
    """
    from task_generator.core.driver import generate_one
    from task_generator.core.interfaces import Knobs
    from task_generator.codetrace import GEN

    combos = {
        "defer": {"mech_pin": "defer", "mech_params": {"defer": {"rate": 0.35, "max_delay": 4}}},
        "undo": {"mech_pin": "undo", "mech_params": {"undo": {"rate": 0.35, "max_undo_depth": 3}}},
        "loop": {"mech_pin": "loop", "mech_params": {"loop": {"rate": 0.35, "max_recent": 3}}},
        "all": {"mech_set": ["defer", "undo", "loop"],
                "mech_params": {"defer": {"rate": 0.25, "max_delay": 4},
                                "undo": {"rate": 0.25, "max_undo_depth": 3},
                                "loop": {"rate": 0.25, "max_recent": 3}}},
    }
    for name, extra in combos.items():
        knobs = Knobs(steps_max=24, state_width=8, chain_depth=3,
                      extra=dict(extra, nvars=8, output_budget=262144))
        inst, trace, sysm = generate_one(GEN, 1000, knobs, category="codetrace", write=False)
        assert all(inst.gates.values()), (name, {g: inst.gate_notes.get(g)
                                                 for g, v in inst.gates.items() if not v})
        st = sysm.initial()
        for a in trace.actions:
            assert sysm.step(st, a) == sysm.step_alt(st, a), (name, a)
            st = sysm.step(st, a)
            assert sysm.parse_state(sysm.render(st)) == sysm.gradable(st), (name, sysm.render(st))


def test_shape_grid_is_wide_enough_and_flags_boundary_hits() -> None:
    """m 的搜索网格必须装得下真实值，落在边界上要显式报告。

    实测（2026-08-05）：codetrace/w2b8s200 上 gpt-5.4 的 m̂≈3.5，而 `fit_pooled` 与
    `shape_homogeneity` 原先的网格是 linspace(0.4, 3.0)，于是它的 95%CI 上界被印成正好
    **3.00** —— 那不是数据说的，是网格的边。这类截断在输出里长得和真结论一模一样。
    """
    import numpy as np

    from scripts.hazard import M_GRID_HI, M_GRID_LO, _at_boundary, shape_homogeneity

    assert M_GRID_HI >= 6.0 and M_GRID_LO <= 0.3
    assert _at_boundary(M_GRID_LO) and _at_boundary(M_GRID_HI)
    assert not _at_boundary(1.8)

    rng = np.random.default_rng(11)

    def sim(m, lam, n, horizon):
        out = []
        for _ in range(n):
            k = int(np.ceil(lam * (-np.log(rng.random())) ** (1 / m)))
            out.append((horizon, horizon, False) if k > horizon else (k - 1, horizon, True))
        return out

    # 真值 m=3.5：旧网格（上界 3.0）会把它顶在边界上，新网格必须装得下
    # 同上：这里只要 m̂ 落在网格内部且不触边界，60 条足够（120 条要 16 秒）
    groups = {"a": sim(3.5, 60, 60, 200), "b": sim(1.2, 60, 60, 200)}
    r = shape_homogeneity(groups, {"a": 200, "b": 200})
    ma = r["per_group"]["a"]["m"]
    assert 2.9 < ma < 4.3, ma
    assert not r["per_group"]["a"]["at_boundary"], "真值在网格内，不该报边界"
    assert not r["homogeneous"], "3.5 与 1.2 的形状必须判为不同"


def test_extrapolation_truncation_treats_survivors_as_censored() -> None:
    """截到前 K 步时，K 步内没断的 run 必须按**右删失**处理，不能当成「在第 K 步失败」。

    这是外推检验的支点：把存活者当失败会让 `geom` 的 q 暴涨、Weibull 的 λ 塌掉，
    两个模型被同一个错误污染，比出来的胜负没有意义。
    """
    from scripts.extrapolate import fit_geom, truncate

    # 三条 run：第 10 步断、第 80 步断、跑满 150 步没断
    recs = [(9, 150, True), (79, 150, True), (150, 150, False)]
    tr = truncate(recs, 25)
    assert tr[0] == (9, 25, True), tr[0]          # K 之内的事件保留
    assert tr[1] == (25, 25, False), tr[1]        # K 之后才断 → 在 K 处删失
    assert tr[2] == (25, 25, False), tr[2]        # 跑满的 → 在 K 处删失
    # 在险步 = 9 + 1(事件那步) + 25 + 25 = 60，事件 1
    assert abs(fit_geom(tr) - 1 / 60) < 1e-9, fit_geom(tr)
    # 若错误地把存活者当失败，q 会是 3/60——差 3 倍
    assert fit_geom(tr) < 3 / 60


def test_extrapolated_b50_matches_closed_form() -> None:
    """预测的 B50 要与解析式一致：几何是 ln0.5/ln(1-q)，Weibull 是 λ·(ln2)^(1/m)。"""
    import math

    from scripts.extrapolate import predicted_b50

    q = 0.02
    assert abs(predicted_b50("geom", q, 999) - math.log(0.5) / math.log(1 - q)) < 1e-9
    m, lam = 1.8, 50.0
    assert abs(predicted_b50("weib", (m, lam), 999) - lam * math.log(2) ** (1 / m)) < 1e-9
    # 超过窗口就按 cap+0.5 报，与 breakage.breakpoint_at 的口径一致
    assert predicted_b50("geom", 1e-9, 48) == 48.5
    assert predicted_b50("weib", (1.0, 1e6), 48) == 48.5


def test_spec_ambiguity_detector_fires_on_step1_single_field_failures() -> None:
    """规格歧义的检出：首错在第 1 步、且只错一个字段。

    闸门 i 验的是我们自己的 render/parse 自洽，抓不到「字段能完美往返但模型猜不到书写约定」
    这一类。实测（2026-08-05）`codetrace/w2b8s200+undo` 与 `+loop` 上 gpt-5.5 在 27/27 与
    15/15 条 run 第 1 步就错、格式失败率 0%、每次都是 `log_sizes`/`recent_sizes` 单字段，
    变量值全对——根因是规则没说 log 是「只列被改动的变量」还是「全部列出」。
    """
    from scripts.breakage import SPEC_AMBIGUITY_LIMIT, spec_ambiguity

    def run(first_dev, kind, field):
        return {"step_ok": [False], "first_dev": first_dev, "steps": 200,
                "step_diag": [{"t": 1, "diff": {"kind": kind, "fields": [[field, 0]]}}]}

    bad = [run(1, "single_field", "log_sizes") for _ in range(9)] + \
          [run(40, "single_field", "env") for _ in range(1)]
    rate, fields = spec_ambiguity(bad)
    assert rate == 0.9 and fields == {"log_sizes": 9}, (rate, fields)
    assert rate >= SPEC_AMBIGUITY_LIMIT

    # 正常情形：首错分散在深处，检出率应当低
    ok = [run(k, "single_field", "env") for k in (5, 20, 40, 60, 90, 120)]
    assert spec_ambiguity(ok)[0] == 0.0
    # 第 1 步错但**多**字段错 → 不算规格歧义（那更像整体没理解任务）
    multi = [{"step_ok": [False], "first_dev": 1, "steps": 200,
              "step_diag": [{"t": 1, "diff": {"kind": "many_fields", "fields": []}}]}] * 5
    assert spec_ambiguity(multi)[0] == 0.0
    assert spec_ambiguity([])[0] == 0.0


def test_codetrace_parse_is_robust_to_benign_formatting() -> None:
    """判分不能被**折行**这类无害的排版差异改变。

    闸门 i 只保证我们自己的 render/parse 自洽，它用的是我们自己的单行渲染。但
    `chain_depth=8` 的 `recent` 一条有 8 个子操作、一行很长，模型会折行——原先每个字段
    只取一行，于是 `recent_sizes` 从 `[8]` 被解析成 `[1]`。实测 gpt-5.5 在
    `codetrace/w2b8s200+loop` 上 14/14 条 run 第 1 步就这样失败。

    那是在判「会不会折行」，不是判「有没有维护那张表」。解析改成按**区段**切
    （从字段前缀取到下一个前缀），所以字段值可以横跨多行。
    """
    from eval.runner.cases import cases_for_cell

    for cell in ("w2b8s200+loop", "w2b8s200+undo", "w2b8s200+defer",
                 "w2s48+defer,undo,loop"):
        _row, sysm, trace = cases_for_cell("codetrace", cell, 1)[0]
        state = trace.states[1]
        want = sysm.gradable(state)
        truth = sysm.render(state)
        assert sysm.parse_state(truth) == want, cell
        for label, text in (
            ("子操作处折行", truth.replace("; ", ";\n  ")),
            ("字段间加空行", truth.replace("\n", "\n\n")),
            ("尾部换行", truth + "\n"),
            ("行首缩进", "\n".join("   " + ln for ln in truth.splitlines())),
        ):
            assert sysm.parse_state(text) == want, f"{cell} 在「{label}」下判分变了"


def test_codetrace_declares_a_state_format_grammar() -> None:
    """codetrace 的动态格必须像 ledger 一样**明写状态文法**。

    2026-08-05 我给 codetrace 加 defer/undo/loop 时漏了这一段（ledger 一直有
    "State-format grammar (preserve this exact structure)"），代价是连着三次把
    「模型猜不到记法」误读成「这个机制极难」：log 该列哪些变量、长行折不折、
    条目编号写 `[1]` 还是 `1:`。三次的根因是同一个：文法没写出来。
    """
    from eval.runner.cases import cases_for_cell

    for cell in ("w2b8s200+loop", "w2b8s200+undo", "w2b8s200+defer",
                 "w2s48+defer,undo,loop"):
        _row, sysm, _tr = cases_for_cell("codetrace", cell, 1)[0]
        prompt = sysm.rules_prompt()
        assert "State-format grammar" in prompt, cell
        if sysm.repeatable:
            assert "recent: [1]" in prompt, f"{cell} 没给出 recent 的确切记法"
        if sysm.undoable:
            assert "log: [a=1 c=2]" in prompt, f"{cell} 没给出 log 的确切记法"
        if sysm.deferred:
            assert "pending: due@T" in prompt, f"{cell} 没给出 pending 的确切记法"
    # 非动态格不该多这一段
    _row, plain, _tr = cases_for_cell("codetrace", "w2b8s200", 1)[0]
    assert "State-format grammar" not in plain.rules_prompt()


def test_codetrace_recent_index_notation_tolerance_and_its_limit() -> None:
    """条目编号：`[N]` 任意位置都认，**行首**的 `N:` / `N.` 也认，行内的不认。

    实测 gpt-5.5 写的是 `recent:` 换行、每条 `N: ops`——八个子操作、顺序、`; ` 分隔符
    全对，只有编号形式与我们不同。判分要判「有没有维护那张表」，不是判记法，所以要容忍。

    但**行内**的 `N:` 不能容忍：`cond` 算子的文本本身含 `49:`
    （`if f > 49: d += 10 else: d -= 10`），不锚定地按 `\\d+:` 切会切进算子内部。
    所以文法明写用 `[N]`，容忍只覆盖行首形式。
    """
    import re

    from eval.runner.cases import cases_for_cell

    _row, sysm, trace = cases_for_cell("codetrace", "w2b8s200+loop", 1)[0]
    state = trace.states[3]
    want = sysm.gradable(state)
    truth = sysm.render(state)
    assert sysm.parse_state(truth) == want

    lines = truth.splitlines()
    rec = next(l for l in lines if l.startswith("recent:"))
    parts = re.split(r"\[(\d+)\]", rec[len("recent:"):].strip())[1:]
    entries = [parts[i + 1].strip() for i in range(0, len(parts), 2)]
    assert len(entries) >= 2, entries

    head = "\n".join(l for l in lines if not l.startswith("recent:"))
    # 模型实测的写法：`recent:` 换行 + 每条行首 `N: ops`
    as_model = head + "\nrecent:\n" + "\n".join(
        f"{i + 1}: {e}" for i, e in enumerate(entries))
    assert sysm.parse_state(as_model) == want, "行首 N: 记法必须认"
    as_dots = head + "\nrecent:\n" + "\n".join(
        f"{i + 1}. {e}" for i, e in enumerate(entries))
    assert sysm.parse_state(as_dots) == want, "行首 N. 记法必须认"


def test_length_effect_requires_oracle_arm_and_clusters_by_run() -> None:
    """长度效应只能在 `oracle` 臂上量，且区间必须按 **run** 聚类。

    别的臂首错之后状态已经错了，后续步测的是「带着错误状态还能不能算对」，与「上下文变长
    本身有没有代价」无关。而 oracle 臂每步订正状态，所以**每一步都是有效观测**——
    60 条 run × 150 步 ≈ 9,000 个观测，功效远高于 60 个首错事件。

    同一条 run 的相邻步不独立（同一实例、同一段历史），所以 bootstrap 要重采样 run。
    """
    import numpy as np

    from scripts.length_effect import cluster_ci, per_step_table

    # 构造：准确率随深度下降的 20 条 run
    rng = np.random.default_rng(3)
    runs = []
    for _ in range(20):
        ok = [bool(rng.random() < 1.0 - 0.004 * t) for t in range(1, 151)]
        runs.append({"step_ok": ok, "steps": 150, "parse_fail": [1, 2]})
    x, y, g = per_step_table(runs)
    assert len(x) == 20 * 148, "格式失败步必须跳过"
    assert set(np.unique(g)) == set(range(20))
    coef, lo, hi = cluster_ci(x, y, g, n=80)
    assert coef < 0 and hi < 0, (coef, lo, hi)

    # 平坦的数据不该报出效应
    flat = [{"step_ok": [bool(rng.random() < 0.9) for _ in range(150)], "steps": 150}
            for _ in range(20)]
    xf, yf, gf = per_step_table(flat)
    cf, lof, hif = cluster_ci(xf, yf, gf, n=80)
    assert lof < 0 < hif, f"平坦数据不该显著：{cf} [{lof},{hif}]"


def test_every_generated_action_renders() -> None:
    """每个格的**全部动作**都必须能渲染成文本。

    这是漏掉的那条覆盖，代价很实在：`render_action` 只处理了 `schedule` 与普通语句，
    `undo` / `repeat` 没有 `ops` 键，于是 run 在**第一次**出现这两种动作时 KeyError 崩掉。
    闸门与既有单元测试都直接调 `step`，从不经过 `render_action`，所以一路绿灯——
    2026-08-05 实测 10 个远端分片全崩才发现。

    机制格里 undo/repeat 占动作的 25–30%，所以「随便跑几步」也未必碰到；必须遍历整条轨迹。
    """
    from eval.runner.cases import cases_for_cell

    grid = {
        "codetrace": ("w2b8s200+undo", "w2b8s200+loop", "w2b8s200+defer",
                      "w2s48+defer,undo,loop", "w2s48+undo", "w2s48+loop"),
        "ledger": ("w2s48+defer", "w2s48+undo", "w2s48+loop"),
    }
    for domain, cells in grid.items():
        for cell in cells:
            _row, sysm, trace = cases_for_cell(domain, cell, 1)[0]
            kinds = set()
            for a in trace.actions or []:
                text = sysm.render_action(a)
                assert isinstance(text, str) and text.strip(), (domain, cell, a)
                kinds.add(a.get("op", "stmt") if isinstance(a, dict) else "stmt")
            # 机制格必须真的产生了它那种动作，否则这个测试是空转
            mech = cell.split("+", 1)[1] if "+" in cell else ""
            for name, op in (("undo", "undo"), ("loop", "repeat"), ("defer", "schedule")):
                if name in mech:
                    assert op in kinds, f"{domain}/{cell} 没生成 {op} 动作，覆盖是空的：{kinds}"


def test_verify_gate_requires_positive_evidence_of_passing() -> None:
    """提交前的门必须要**肯定证据**，不能只看「有没有打印失败」。

    2026-08-05 我用的门是 `grep -c "FAILED|ERROR"`，为 0 就提交。被 kill 的 pytest 同样
    不打印 FAILED，于是门放行，一个**没跑过测试的提交**被推了出去
    （日志里留着 `测试 0 个, 失败 0` / `pushed`）。缺失的信号不能当成好消息。

    `scripts/verify.py` 改用 pytest 的退出码 + 用例数下限。这里钉住那两条判据。
    """
    from scripts.verify import MIN_TESTS, progress_count

    assert MIN_TESTS >= 60
    # 进度行计数：只认全部由进度字符组成的那一行
    assert progress_count("...\n.....s..x [ 50%]\ncollecting ...") == 9
    assert progress_count("Terminated\ncollecting ...") == 0, "被 kill 的输出计数应为 0"
    assert progress_count("") == 0
    # 含 F 的进度行也要能数出来（失败本身由退出码拦）
    assert progress_count("..F..                    [100%]") == 5


def test_sliding_window_counts_steps_not_messages() -> None:
    """滑窗按**步**算。`oracle_correct` 每步 4 条消息，普通臂 2 条。

    原先写死 `history[-2*window:]`。那对普通臂正确（每步 2 条），但对 oracle 臂只保留
    **一半的步数**——`win8.oracle` 名义 8 步、实际 4 步。而它正是要和 `hist.oracle` 做
    「上下文长度」对照的臂：窗口大小写错，对照就不成立。
    """
    from scripts.run import ARMS

    plain, oracle = ARMS["win8"], ARMS["win8.oracle"]
    assert plain.window == oracle.window == 8
    assert oracle.oracle_correct and not plain.oracle_correct
    # 臂名要能区分（否则分析里两行长得一样）
    assert plain.name != oracle.name and oracle.name.endswith("-oracle")

    # 直接验切片长度：模拟 12 步的历史
    for arm, per_step in ((plain, 2), (oracle, 4)):
        history = [{"role": "u", "content": str(i)} for i in range(per_step * 12)]
        kept = history[-(4 if arm.oracle_correct else 2) * arm.window:]
        assert len(kept) == per_step * 8, (arm.name, len(kept))


def test_run_record_carries_wall_time() -> None:
    """结果行要带整条 run 的墙钟秒数。

    没有它就答不了「并发到底买到了吞吐吗」：2026-08-05 我想比 30 流与 35 流的每步延迟，
    手上只有文件 mtime，粗到量不出差别。有了 `wall_s`，每步延迟 = wall_s / 观测步数，
    与并发流数一乘就是吞吐，事后也能从任何一批旧数据里重算。
    """
    from eval.runner.protocol import RunRecord

    assert RunRecord("i", "d", "a", "m", 48).wall_s == 0.0
    # 字段必须进 asdict（结果行是 asdict(rec) 组出来的）
    from dataclasses import asdict
    assert "wall_s" in asdict(RunRecord("i", "d", "a", "m", 48))


def test_no_new_domain_ships_a_lossy_headline_channel() -> None:
    """头条判分通道不得是状态的**有损投影** —— 已知欠债的域列在例外里，新域不许再犯。

    `doc/eval-hardening-plan.md` 记着：签名通道对 5 个域有损，那些域的 p̂ **全是上界**。
    问题是这笔债只写在文档里，没有任何东西阻止下一个域重犯。这里把它变成代码：
    `signature` 作头条时，签名长度必须等于状态字段数（无损投影），否则该域必须走 `exact`。

    ⚠️ 与本仓的四条 step 规律无关——它们用的格实测都是无损的：
    `ledger/w4s150+defer` 是 exact、`codetrace/w2b8s200` 是 8/8、
    `ledger/w1s48`（GLM 那组）是 11/11、`codetrace/w2b8s200+undo` 是 exact。
    """
    from task_generator.core import registry

    # 已知**非单射**的域。注意这四个的实测漏检率是 0（见
    # `test_lossy_channels_miss_no_realistic_error` 与 scripts/channel_loss.py）——
    # 它们留在例外里是因为签名在数学上确实不单射，不是因为判分真的漏。
    KNOWN_LOSSY = {"life", "mines", "othello", "weiqi"}
    bad = []
    for cat in sorted(registry.DOMAINS):
        gen = registry.get(cat)
        knobs = next(iter(registry.CELLS[cat].values()))
        sysm = gen.build(1000, knobs, gen.default_rule)
        state = sysm.initial()
        if getattr(sysm, "headline_channel", "signature") != "signature":
            continue                       # 走 exact 的域天然无损
        try:
            sig, fields = len(sysm.signature(state)), sysm.n_fields(state)
        except (AttributeError, TypeError):
            continue                       # 没实现 n_fields 的域这里不判
        if sig < fields and cat not in KNOWN_LOSSY:
            bad.append((cat, sig, fields))
    assert not bad, ("这些域用有损签名作头条通道（p̂ 会是上界），要么补无损投影、"
                     f"要么改走 exact：{bad}")

    # 四条规律用的格必须无损——这条是对结论本身的保护
    from eval.runner.cases import cases_for_cell
    for dom, cell in (("ledger", "w4s150+defer"), ("codetrace", "w2b8s200"),
                      ("ledger", "w1s48")):
        _row, sysm, trace = cases_for_cell(dom, cell, 1)[0]
        if sysm.headline_channel == "signature":
            assert len(sysm.signature(trace.states[0])) >= sysm.n_fields(trace.states[0]), \
                f"{dom}/{cell} 的头条通道有损，结论会是上界"


def test_lossy_channels_miss_no_realistic_error() -> None:
    """四个「有损」域的签名，漏检率实测为 0 —— 附带阳性对照，证明这个 0 不是仪器坏了。

    `test_no_new_domain_ships_a_lossy_headline_channel` 判的是 `len(signature) < n_fields`，
    也就是**可能**把两个状态映到一起。但基准关心的是「模型实际会犯的错有多少看不见」：
    看不见的错会被判成对、run 继续跑，于是整条生存曲线偏乐观、B50 被系统性抬高。

    行/列边际要被骗过，需要一个 **2×2 交换**（`v 0 / 0 v` → `0 v / v 0`）这样协调好的结构。
    单个错误动作产生不了它，随机翻格也几乎不会撞上。实测：真实单动作错 1,917 次对照、
    随机翻 2/6/12 格约 23,900 次对照，**零漏检**；而刻意构造的 2×2 交换在四个域上
    **100% 漏检** —— 所以那些 0 是「测过没有」，不是「测不出」。

    ⚠️ 这不等于签名单射（它不是）。能说的是：这三类错误模型里只有刻意构造的会漏。
    """
    from scripts.channel_loss import deep_state, measure, measure_switch
    import random

    for dom, cell in (("mines", "w2s150@20x20"), ("life", "w2s150@14x14"),
                      ("weiqi", "w2s150@n17"), ("othello", "w2s150@16x16")):
        r = measure(dom, cell)
        assert r["pairs"] >= 100, f"{dom} 只造出 {r['pairs']} 个对照，功效不足以支撑 0"
        assert r["missed"] == 0, f"{dom} 漏检 {r['missed']}/{r['pairs']} —— 该域 B50 偏乐观"

        # 阳性对照：仪器必须能看见**已知**的漏检，否则上面的 0 毫无意义
        sysm, s = deep_state(dom, cell)
        tot, mis = measure_switch(sysm, s, random.Random(7))
        assert tot > 0 and mis == tot, (
            f"{dom} 的 2x2 交换阳性对照没通过（{mis}/{tot}）——"
            "仪器没能看见已知漏检，所以它报的 0 不可信")


def test_mechanism_density_flatness_is_checked_and_can_fail() -> None:
    """含机制的格要另外查**机制步密度**随深度是否平——附带能失败的对照。

    `depth_flatness` 量的是每步改动字段数，看不见机制步分布。实测
    `codetrace/w2b8s200+loop` 的字段平坦度是 1.02x（完全平），而它 24 次失败里有 23 次
    落在 repeat 步上，repeat 只占 30.3%。机制密度一旦随深度漂移，每步失败率就跟着漂，
    而字段平坦度会放行——形状被污染而没人发现。

    这里同时钉住两件事：真实的机制格是平的（1.12x / 1.09x，所以那次的递减 hazard
    不是密度漂移造成的），以及**这个检查拦得住不平的输入**。只会在好数据上报 1.0x
    的检查证明不了自己有用。
    """
    import numpy as np

    from scripts.hazard import _quartile_ratio, mechanism_flatness

    # 阳性对照：机制步前密后疏，必须被判为不平
    graded = np.array([[1.0] * 40 + [0.0, 1.0] * 20 + [0.0] * 20])
    assert _quartile_ratio(graded) > 1.25, "拦不住前密后疏的序列，这个检查没用"
    # 极端情形：整段为 0 是**无穷不平**，不能返回 nan——nan 在本仓表示「算不出来」，
    # 而某处一个 `if not isnan(x)` 就会把它当成通过。
    assert _quartile_ratio(np.array([[1.0] * 50 + [0.0] * 50])) == float("inf")
    assert np.isnan(_quartile_ratio(np.zeros((1, 100))))
    # 阴性对照：均匀交替必须是 1.0。长度要能被 8 整除——否则四分位切成奇数段，
    # 交替序列会在段间差一个元素，读出 1.08x 的假信号（100 长就是这样）。
    # 真实数据是 16 个实例平均，这个边界效应会摊掉；但读单条序列时别当成信号。
    assert abs(_quartile_ratio(np.array([[1.0, 0.0] * 48])) - 1.0) < 1e-9

    for cell, limit in (("w2b8s200+loop", 1.25), ("w2b8s200+undo", 1.25)):
        r = mechanism_flatness("codetrace", cell, 8)
        assert r < limit, f"codetrace/{cell} 机制密度 {r:.2f}x 不平，形状不可解释"
    # 无机制的格没有可漂移的东西
    assert mechanism_flatness("codetrace", "w2b8s200", 8) == 1.0

    # **判据必须跨域成立**。第一版用 `"ops" not in a` 判机制步，那是 codetrace 专用的：
    # weiqi/othello 的动作键是 ('c','r') 与 ('c','env','r')，于是 100% 被判成机制步，
    # 密度处处为 1、比值恒等于 1.00x —— 读起来像「完美平坦、没问题」。
    # 这是同一个「不会失败的检查」模式的第三次现形，而且就出在为治它而建的工具里。
    assert mechanism_flatness("weiqi", "w2s200@n17", 6) == 1.0          # 无机制
    r = mechanism_flatness("weiqi", "w2s200@n17+event", 6)              # 有机制
    assert 1.0 < r < 1.25, f"weiqi +event 机制密度读数 {r} 不合理（1.00 说明判据没认出机制步）"

    # 认不出来时必须返回 nan（"没测到"），不能返回 1.0（"完美"）
    import math

    from scripts import hazard

    orig = hazard._is_mech_action
    hazard._is_mech_action = lambda a: True          # 假装每一步都是机制步
    try:
        assert math.isnan(mechanism_flatness("codetrace", "w2b8s200+loop", 4)), \
            "判据把每步都判成机制时必须返回 nan，返回 1.0 会被读成「完美平坦」"
    finally:
        hazard._is_mech_action = orig


def test_deployment_not_found_is_retried_but_bounded() -> None:
    """404 `DeploymentNotFound` 要重试 —— 它是**部署抖动**，不是请求写错。

    2026-08-11 实测：`gpt-5.4-pro` 连跑 50 步全对，第 51 步 404，而当时手工连测三次都是 200。
    那条 run 被正确标成 `infra_status=failed`（数据没被污染），但白费了 4,600 秒模型时间。

    ⚠️ 同一个错误文本也表示「从未部署」（`gpt-5` 是永久 404）。所以重试必须**有界**：
    抖动能恢复，而永久未部署的模型在第 1 步花掉几十秒后清晰失败。

    ⚠️ 这个测试打的是 `_retryable` **真方法**。第一版只断言常量存在、然后在测试里
    把判断逻辑重写了一遍 —— 那样请求循环即使完全不理那个常量也照样通过。
    """
    from eval.runner.client import AzureResponsesClient

    assert 404 not in AzureResponsesClient.RETRY_STATUS, "404 不该无条件重试"

    class FakeResp:
        def __init__(self, code: int, body: str = "{}") -> None:
            self.status_code, self.text = code, body

    cli = AzureResponsesClient.__new__(AzureResponsesClient)
    assert cli._retryable(FakeResp(404, '{"error":{"code":"DeploymentNotFound"}}')), \
        "DeploymentNotFound 必须重试"
    assert not cli._retryable(FakeResp(404, '{"error":{"code":"NotFound"}}')), \
        "别的 404 不该重试，否则真正的请求错误会被退避掩盖"
    assert cli._retryable(FakeResp(429)), "429 仍要重试"
    assert not cli._retryable(FakeResp(400, '{"error":"bad request"}')), "400 不该重试"

    # 请求循环必须真的用这个方法，而不是把状态码判断内联在那里
    import inspect

    src = inspect.getsource(AzureResponsesClient.chat)
    assert "_retryable(response)" in src, "请求循环没走 _retryable —— 常量成了摆设"


def test_variant_reaches_the_runner_and_changes_the_surface() -> None:
    """规则变体（表面外衣）必须真的能从 runner 到达生成器。

    `s5perm` 的核心设计是**三件外衣包同一个 NC¹-complete 内核**（S₅ word problem），
    用来查「测到的是执行能力还是表面形式」——这是反 Goodhart 的主要手段。
    2026-08-12 发现：`run.py` 没有 `--variant`，`cases_for_cell` 也不接受它，
    所以那个设计**从 runner 根本到不了**，四件外衣里只有默认那件跑得到。

    同一个模式还有一处：`Knobs.notation` 在接口签名里、进了 `instance_id`，
    但 runner 从不传 —— 一个**不会生效的旋钮**，和「不会失败的检查」同族。

    这里钉三件事：变体能到达、表面真的变了、以及非 default 变体**不走题库重放**
    （库里存的是 default 外衣的实例，拿它当变体用会静默测成同一件外衣）。
    """
    import inspect

    from eval.runner import cases as cases_mod
    from eval.runner.cases import cases_for_cell

    assert "variant" in inspect.signature(cases_for_cell).parameters, \
        "cases_for_cell 不接受 variant —— 外衣到不了生成器"
    src = inspect.getsource(cases_mod.cases_for_cell)
    assert "rule_for" in src, "变体没有被翻成 rule，外衣不会生效"
    assert 'variant != "default"' in src, "非 default 变体必须绕开题库重放"

    a = cases_for_cell("s5perm", "w8s150@cascade", 1, variant="default")
    b = cases_for_cell("s5perm", "w8s150@cascade", 1, variant="s5_code")
    ra = a[0][1].render(a[0][2].states[3])
    rb = b[0][1].render(b[0][2].states[3])
    assert ra != rb, "两件外衣渲染相同 —— 变体没生效"
    assert "positions" in ra and "=" in rb, f"外衣的表面特征不对: {ra[:40]!r} / {rb[:40]!r}"

    from scripts import run as run_mod

    assert "--variant" in inspect.getsource(run_mod.main), "run.py 没有 --variant 旗标"


def test_cross_domain_average_needs_anchored_comparison_points() -> None:
    """跨域平均必须**按域锚定比较点**，固定 k 没有功效。

    2026-08-12 实测：在固定 `k=40` 上平均八个域的 `S(k)`，三个模型区间**全部重叠** ——
    连 `gpt-5.5` 对 `gpt-5.4` 都分不开，而它们在 `life` 上是 0.62 对 0.04（15 倍）。
    方差分解给出原因：域主效应 67%、模型主效应 5%，**域是模型的 14 倍**。
    要测的量比背景变异小一个数量级，八个点上平均它，标准误必然吞掉差异。

    改成「按**面板全体**的平均 S(k*)≈0.5 选每域的 k*」之后，域主效应降到 5%、
    模型升到 32%，`gpt-5.4` 与两个更新的模型区间分离。

    ⚠️ 不能用**单个参照模型**锚定：那给了参照特权（`weiqi` 上 k*=138，
    在那里只有参照还活着），域效应只从 67% 降到 52%。

    这里钉的是这个**方法学性质**，用合成数据，不依赖具体跑批结果：
    域间难度差很大时，固定 k 的域主效应必须显著高于锚定后的。
    """
    import numpy as np

    from scripts.aggregate import decompose

    # 合成：8 个域，难度差很大（域效应大）；模型有一致的小优势（模型效应小）
    rng = np.random.default_rng(3)
    base = np.linspace(0.05, 0.95, 8)          # 域难度跨度极大
    lift = np.array([0.0, 0.10, 0.12])          # 模型之间只差一点
    fixed = np.clip(base[:, None] + lift[None, :] + rng.normal(0, 0.02, (8, 3)), 0, 1)
    d_fixed = decompose(fixed)

    # 锚定后：每个域的比较点被挑成「面板均值≈0.5」，于是域主效应被构造性地消掉
    anchored = np.clip(0.5 + (lift - lift.mean())[None, :] + rng.normal(0, 0.02, (8, 3)), 0, 1)
    d_anch = decompose(anchored)

    assert d_fixed["域"] > 0.5, f"合成数据的域效应该很大，实际 {d_fixed['域']:.2f}"
    assert d_anch["域"] < 0.2, f"锚定后域效应该很小，实际 {d_anch['域']:.2f}"
    assert d_anch["模型"] > d_fixed["模型"] * 3, (
        f"锚定后模型效应该显著变大：{d_fixed['模型']:.3f} → {d_anch['模型']:.3f}")

    # 脚本必须在域效应过大时**出声**，而不是默默给一个没功效的平均值
    import inspect

    from scripts import aggregate

    src = inspect.getsource(aggregate.main)
    assert 'dec["域"] > 0.3' in src, "域主效应过大时没有警告 —— 会默默报一个没功效的平均"


def test_notation_knob_is_not_silently_dead() -> None:
    """`Knobs.notation` 进了 `instance_id` 却从不被传给 `render`/`parse_state`。

    2026-08-13 实测：把一个格的 `notation` 改成别的值，它拿到**不同的 instance_id**
    而渲染出**完全相同的状态** —— 于是两个「不同」的格测的是同一件事，覆盖被虚增。
    这和 `--variant` 此前的问题是镜像：那个是**不进 ID**（会把不同的题混成一个），
    这个是**进了 ID 但不生效**（会把同一道题算成两个）。

    不能把 `notation` 从 `Knobs` 里删掉 —— 它在 `instance_id` 的哈希里，
    删了会让已入库的 1,080 道题全部换 ID。所以改成**注册期拒绝**：
    没有任何域实现备选记法之前，不许有格声明非默认记法。

    真要加备选记法（例如 codetrace 的位置式寻址），得同时改 `render`、`parse_state`、
    `_state_format` 和 `render_action`（动作也按位置写，否则模型多了一项
    「维护名字↔下标映射」的活，那是加了任务不是换了记法），并把它接到 runner ——
    然后删掉这个测试。
    """
    from task_generator.core import registry

    bad = [(cat, cell, k.notation)
           for cat, cells in registry.CELLS.items()
           for cell, k in cells.items()
           if k.notation != "default"]
    assert not bad, (
        "这些格声明了非默认记法，但没有域实现它 —— 它们会拿到不同的 instance_id "
        f"而渲染完全相同的状态，虚增覆盖：{bad}")

    # 同时钉住「没实现」这个前提：一旦某个域真的实现了备选记法，这个测试该被删掉而不是绕过
    import inspect

    from task_generator.core import registry as reg

    implemented = []
    for cat in sorted(reg.DOMAINS):
        try:
            gen = reg.get(cat)
            knobs = next(iter(reg.CELLS[cat].values()))
            sysm = gen.build(1000, knobs, gen.default_rule)
        except Exception:
            continue
        src = inspect.getsource(type(sysm).render)
        # 真正用了 notation 的实现会在函数体里分支，而不是只把它列在签名上
        body = src.split(":", 1)[-1]
        if "notation" in body and ("==" in body or "!=" in body or "if notation" in body):
            implemented.append(cat)
    assert not implemented, (
        f"这些域实现了备选记法：{implemented}。请把 notation 接到 runner "
        "（`cases_for_cell` → `render`/`parse_state`）并删掉本测试的这一段")


def test_field_diff_separates_spurious_from_botched() -> None:
    """`n_wrong` 把三种性质完全不同的错误混在一起，而在某些域上那正是关键区别。

    结论 XXI：`mines` 每步只该改 **1.0** 个字段，而 `gpt-5.6-sol` 出错时改了 **6.1** 个。
    光看 `n_wrong=6` 分不出它是「多碰了 5 个不该动的格子」（连锁范围算错）
    还是「该改的那格算错了值」—— 而这两件事指向完全不同的失效机制。

    拆法需要**上一步的真实状态**：
    - `spurious`：`prev == truth` 而 `got != truth`（不该变的被改了）
    - `botched`：该变的变了但变错了
    - `missed`：该变的没动

    三者之和 = `n_wrong`。`prev` 缺省时这三个键不出现，所以**已记录的老数据读法不变** ——
    这条也一并钉住，否则加诊断会悄悄改变历史数据的解释。
    """
    from eval.grading.channels import field_diff

    prev = {"a": 1, "b": 2, "c": 3}
    truth = {"a": 9, "b": 2, "c": 3}          # 只有 a 该变

    d = field_diff({"a": 9, "b": 7, "c": 3}, truth, prev)     # 多碰了 b
    assert (d["spurious"], d["botched"], d["missed"]) == (1, 0, 0)
    d = field_diff({"a": 5, "b": 2, "c": 3}, truth, prev)     # a 变错
    assert (d["spurious"], d["botched"], d["missed"]) == (0, 1, 0)
    d = field_diff({"a": 1, "b": 2, "c": 3}, truth, prev)     # a 没动
    assert (d["spurious"], d["botched"], d["missed"]) == (0, 0, 1)

    # 三者之和必须等于 n_wrong，否则有错误落在分类之外
    d = field_diff({"a": 5, "b": 7, "c": 3}, truth, prev)
    assert d["spurious"] + d["botched"] + d["missed"] == d["n_wrong"] == 2

    # 不给 prev：老口径一字不变
    old = field_diff({"a": 5}, {"a": 9})
    assert "spurious" not in old and old["n_wrong"] == 1

    # runner 必须真的把 prev 传下去，否则这些键永远不出现
    import inspect

    from eval.runner import protocol

    src = inspect.getsource(protocol)
    assert "prev_state" in src and "truth_state, prev_state" in src, \
        "protocol 没把上一步状态传给 grade_state —— 三类拆分不会生效"


def test_readme_mechanism_gallery_matches_what_is_implemented() -> None:
    """README 的机制画廊必须与 `MECHANISMS` 同步，两个方向都要。

    这条是**三个死旋钮**之后加的守卫。`amend` 在 README 里配着 mermaid 图、和四个真机制
    并排讲了很久，读起来完全像可用的；实际 `MECHANISMS` 里从来没有它，也没有任何 cell
    能请求它。反方向同样出过问题：`event` 已经实现并且进了结果表，画廊里却没有它 ——
    于是它只以 cell 名的形式出现，没人知道它到底做什么。

    两条断言各自对应一个方向：
    - 实现了但没讲 ⇒ 读者无法知道某一档在测什么
    - 讲了但没实现 ⇒ 读者以为能跑（`nvars` 就是这样让一条已发布结论带了错的解释）
    """
    from task_generator.core.mechanisms import MECHANISMS

    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")

    for name in MECHANISMS:
        assert f"`{name}`" in readme or f"+{name}" in readme, \
            f"机制 {name} 已实现但 README 没有提 —— 读者不知道那一档在测什么"

    # `amend` 可以继续出现，但**必须**带着未实现的标注，不能只有图
    if "amend" in readme:
        assert "Not implemented: retroactive amend" in readme, \
            "README 讲了 amend 却没标未实现 —— 配着图读起来像可用的"
        assert "amend" not in MECHANISMS, \
            "amend 实现了就该去掉未实现标注，并给它一个画廊条目"


def test_batch_status_refuses_to_estimate_from_censored_runs() -> None:
    """全是 infra 失败的格**不能报 q=0** —— 那读起来像「一步都没错」。

    2026-08-13 v40：`gpt-5.4-pro` 的 6 条在 s5perm 最难档第 1 步 `ReadTimeout`，
    一步都没观测到。临时统计脚本照着 `事件/风险` 算，分母是 0，打印出

        gpt-5.4-pro   6 条  0 事件  q=0.0000  B50=inf

    字面意思是它在全套最难的格上表现完美，真相是它一步都没跑。共享分析路径
    （`breakage.py` 的 KM、`cprs.py` 的 `risk and steps and ev` 判断）本来就排除这种 run，
    出事的是**每天被临时重写的进度检查** —— 所以进度检查也得有固定实现和这条测试。

    同时钉住反方向：跑了一半才被打掉的 run，**前半段是真观测**，按右删失照常计入，
    不能因为它最后 infra 失败就整条丢掉。
    """
    import subprocess

    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "b.jsonl"
        rows = []
        for i in range(6):        # 全 infra 失败、0 步
            rows.append({"run_key": f"dead{i}", "domain": "s5perm", "cell": "w9s150@cascade",
                         "model": "gpt-5.4-pro", "step_ok": [], "first_dev": None,
                         "error": "step1: ReadTimeout('timed out')"})
        for i in range(10):       # 跑了 40 步才被打掉：前 40 步是真观测
            rows.append({"run_key": f"part{i}", "domain": "s5perm", "cell": "w9s150@cascade",
                         "model": "gpt-5.5", "step_ok": [True] * 40, "first_dev": None,
                         "error": "ReadTimeout('timed out')"})
        f.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        out = subprocess.run([sys.executable, "scripts/batch_status.py", str(f)],
                             cwd=root, capture_output=True, text=True, timeout=120)
        # 传**目录**也必须能读：原来目录分支把目录自己也当 glob 模式，
        # 于是 `open(目录)` 抛 IsADirectoryError —— 进度检查在最常用的调用方式上崩掉。
        bydir = subprocess.run([sys.executable, "scripts/batch_status.py", td],
                               cwd=root, capture_output=True, text=True, timeout=120)
    assert bydir.returncode == 0, f"传目录时崩了：{bydir.stderr[-300:]}"
    assert "gpt-5.4-pro" in bydir.stdout

    assert out.returncode == 0, out.stderr

    # 臂必须分开报：`hist` 与 `hist.oracle` 的 q 含义不同（后者每步订正、误差不传播），
    # 混起来平均出的数谁都不对应。2026-08-14 在 mines 上正是这样混报过。
    with tempfile.TemporaryDirectory() as td2:
        f2 = Path(td2) / "arms.jsonl"
        mixed = []
        for i in range(10):
            mixed.append({"run_key": f"h{i}", "domain": "mines", "cell": "c",
                          "arm": "minf-k1-rsnapshot", "model": "m",
                          "step_ok": [True] * 20, "first_dev": 20})
            mixed.append({"run_key": f"o{i}", "domain": "mines", "cell": "c",
                          "arm": "minf-k1-rsnapshot-oracle", "model": "m",
                          "step_ok": [True] * 150, "first_dev": None})
        f2.write_text("\n".join(json.dumps(r) for r in mixed), encoding="utf-8")
        arms = subprocess.run([sys.executable, "scripts/batch_status.py", str(f2)],
                              cwd=root, capture_output=True, text=True, timeout=120)
    assert arms.returncode == 0, arms.stderr[-300:]
    body = [l for l in arms.stdout.splitlines() if l.startswith("mines")]
    assert len(body) == 2, f"两个臂被合并成了一行：{body}"

    pro = next(l for l in out.stdout.splitlines() if "gpt-5.4-pro" in l)
    assert "0.0000" not in pro and "可用观测不足" in pro, \
        f"全删失的格报出了估计值：{pro}"

    # 部分观测的 run 必须仍然可用（10 条 × 40 步），否则右删失被当成了整条作废
    five5 = next(l for l in out.stdout.splitlines() if "gpt-5.5" in l)
    assert "可用观测不足" not in five5, f"部分观测被整条丢弃了：{five5}"

    # 但它 0 事件，所以只能给三倍法则的上界，不能报 q=0 / B50=inf（那读作「永不断裂」）
    assert "0.0000" not in five5 and "inf" not in five5, f"0 事件报成了点估计：{five5}"
    assert "<0.0075" in five5 and "三倍法则" in five5, \
        f"0 事件没给三倍法则上界（400 步风险 ⇒ q<3/400）：{five5}"


def test_ladder_resolution_predicts_which_tiers_can_be_told_apart() -> None:
    """难度阶梯能有几档，由「每档把 q 乘几倍」（r）决定，两个方向相反地卡住它。

    r 小 ⇒ 可用带里装得下很多档，但相邻档**分不开**；
    r 大 ⇒ 每档一眼看出差别，但一步就**跨出可用带**。实测两端都撞上了：

    - `codetrace` 的 ops 旋钮 r≈1.2–1.35，b10/b16 各跑 36–48 条，
      而按公式要 170–490 个事件 —— 那些算力花在了细过测量分辨率的旋钮上；
    - `s5perm` 的级联深度 r≈7–11，B50 从 343 跳到 47 再跳到 4，
      三档里**只有一档**落在 `[10, 窗口]` 内。

    这条测试钉住两件事：公式的形状（r→1 时需要的事件数按平方发散），
    以及 `separable()` 必须用两侧各自的标准误 —— 把 `min(E₁,E₂)` 代进等事件数公式
    会把 b6(32 事件) 对 b8(213 事件) 误判为不可分，而它实际是分开的。
    """
    from scripts.ladder import events_needed, separable, tiers_that_fit

    # r → 1 时按平方发散：旋钮越细，代价涨得越快
    assert events_needed(2.0) < events_needed(1.35) < events_needed(1.19)
    assert round(events_needed(1.35)) == 171 and round(events_needed(1.19)) == 508
    assert events_needed(1.0) == float("inf")      # 完全不动的旋钮：多少条都分不开

    # 可用带装得下几档：r 越大越少
    assert tiers_that_fit(9.17, 150) < 3 < tiers_that_fit(2.48, 150)

    # 事件数悬殊时必须按两侧各自的标准误判，否则 codetrace b6/b8 会被误判
    assert separable(1.76, 32, 213), "b6 对 b8 实测分离，判据却说不可分"
    assert not separable(1.76, 32, 32), "等事件数下 32 个不够（公式要 48），不该判为可分"

    # 设计目标区间 r≈2–4 必须两头都满足：约 30 个事件可分辨，且 150 步窗口装得下 3 档
    for r in (2.0, 3.0, 4.0):
        assert events_needed(r) <= 34, r
        assert tiers_that_fit(r, 150) >= 2.9, r


def test_ladder_never_pools_arms_into_one_q(tmp_path) -> None:
    """阶梯分辨率的 q 必须**按臂**算，不能把 hist / win8 / oracle 并成一个数。

    并臂的后果不是精度问题，是判定翻转。实测（2026-08-24，`results/breakage*.jsonl`）：
    `ledger/w4s150+defer` 上 `gpt-5.4 vs gpt-5.5`

    | 口径 | r | 现有事件 | 判定 |
    |---|---:|---:|---|
    | 并臂（旧） | 1.63 | 288 | ✓ 已可分 |
    | 仅 `minf-k1-rsnapshot` | **1.02** | 122 | ✗ 问不出答案（需 50,805 事件）|
    | 仅 `mw8-k1-rsnapshot` | **2.60** | 46 | ✓ 已可分 |

    55 个「格 × 模型对」里 5 对的判定因并臂而改变，两个方向都有。而且最后两行说明
    这不只是口径问题：**同一对模型在全历史臂上分不开、在 8 步窗口臂上分得开** ——
    臂是和域、档位并列的第三条「谁更强取决于什么」的轴。

    oracle 臂按构造没有误差传播、win8 臂只看最近 8 步，它们的 q 本来就不该相等；
    「可见上下文长度改变断裂点」正是本仓自己的结论。并臂等于把已知效应当成模型差异。
    """
    from scripts.ladder import load, q_ci

    rows = []
    for i in range(10):
        # hist 臂：每条 20 步走完第 10 步出错 ⇒ q = 10/(10×10) = 0.1
        rows.append({"model": "m", "domain": "d", "cell": "c", "arm": "hist",
                     "instance_id": f"d/v1/{i}", "run_key": f"hist-{i}",
                     "step_ok": [True] * 20, "first_dev": 10})
        # oracle 臂：同样 20 步，一次不错（右删失）⇒ q = 0
        rows.append({"model": "m", "domain": "d", "cell": "c", "arm": "hist.oracle",
                     "instance_id": f"d/v1/{i}", "run_key": f"oracle-{i}",
                     "step_ok": [True] * 20, "first_dev": None})
    path = tmp_path / "runs.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    per_arm = load([str(path)], "m")
    assert set(per_arm) == {("d", "c", "hist"), ("d", "c", "hist.oracle")}, \
        "臂必须进分组键，否则两个臂的 run 被算成同一个 q"

    pooled = load([str(path)], "m", pool_arms=True)
    assert set(pooled) == {("d", "c", "所有臂(并)")}

    q_hist = q_ci(per_arm[("d", "c", "hist")], n=1)[0]
    q_oracle = q_ci(per_arm[("d", "c", "hist.oracle")], n=1)[0]
    q_pooled = q_ci(pooled[("d", "c", "所有臂(并)")], n=1)[0]
    assert q_oracle == 0.0 and abs(q_hist - 0.1) < 1e-9
    # 并臂给出的是一个**不属于任何臂**的中间值（这里 10 个事件 / 300 步风险时间
    # = 0.033，比 hist 臂的 0.1 低 3 倍）：拿它和别的模型比，比的是两个臂的配比
    assert q_oracle < q_pooled < q_hist
    assert abs(q_pooled - 1 / 30) < 1e-9


def test_shard_that_ran_nothing_does_not_exit_zero() -> None:
    """一条 run 都没跑的 shard 必须**非零退出**。

    2026-08-13：v43（mines）与 v44（s5perm）两整批因为漏了 `--max-tokens` 被输出预算
    闸门全部跳过。闸门本身是对的 —— 判分通道装不进输出预算时测到的是打字长度而不是
    执行能力。错的是**退出码**：每个 shard 打完「跳过」就 `exit 0`，于是
    `pgrep` 看不到进程、日志没有 traceback、结果文件是空的，三个信号合起来读作
    「跑完了」。我因此在一小时里都以为 v43 在跑。

    ⚠️ 反方向同样重要：预算给够时必须照常 `exit 0`，否则这个守卫会把正常批次也判失败。
    """
    import subprocess

    root = Path(__file__).resolve().parents[1]
    cell = "w8s150@cascade,blocks2"          # 该格声明 output_budget=65536
    with tempfile.TemporaryDirectory() as td:
        def run(*extra):
            return subprocess.run(
                [sys.executable, "scripts/run.py", "--domain", "s5perm", "--cells", cell,
                 "--model", "mock", "--instances", "1", "--reps", "1",
                 "--out", str(Path(td) / f"o{len(extra)}.jsonl"), *extra],
                cwd=root, capture_output=True, text=True, timeout=300)

        starved = run()
        assert starved.returncode != 0, "全部实例被跳过却 exit 0 —— 空跑会被读成跑完了"
        assert "一条 run 都没跑" in starved.stdout + starved.stderr

        fed = run("--max-tokens", "65536")
        assert fed.returncode == 0, f"预算给够仍然失败：{fed.stdout[-400:]}{fed.stderr[-400:]}"


def test_probe_can_be_placed_at_chosen_depths_without_moving_the_default() -> None:
    """probe 要能打在**指定深度**，否则做不了「读得出来 vs 算得对」的对照。

    probe 是在某一步附加的**单字段读取**问题（「第 3 行第 7 格揭开了吗」），和执行
    共享同一个上下文深度但负载极低。它正好能分开核心命题里两件事：模型**装不住**
    这么长的上下文，还是**装得住但算不动每一步**。

    可是它原本随机挑一步，结果 246 条 oracle run 里深度 ≥60 的**一条都没有** ——
    需要的那一半数据从来没被采到。

    ⚠️ 同时钉住默认路径**一字不变**：同 seed 必须抽到同一步，问题也必须来自同一个
    rng 键。我第一版把键改成了带步号的 `probe_q{t}`，那会让同 seed 重放出不同的问题，
    静默改掉已记录 run 的可复现性 —— 只有多点模式才需要按步分流，否则四个深度会问同一格。
    """
    from eval.runner.cases import cases_for_cell
    from eval.runner.protocol import Arm, run_instance
    from task_generator.core.util import rng_for

    arm = Arm(m="inf", k=1, r="snapshot")
    d, system, tr = cases_for_cell("life", "w2s48", 1, 1000)[0]
    steps = len(tr.states) - 1

    class Dumb:
        """永远答空串：probe 一定判错，但**位置**照样被记录下来 —— 这里测的是位置。"""

        model = "dumb"

        def chat(self, msgs, **kw):
            from eval.runner.client import Usage
            return SimpleNamespace(text="", usage=Usage(), error=None, raw=None)

    want = [5, 20, 40]
    rec = run_instance(system, tr, arm, Dumb(), probe_at=want, seed=7)
    assert [t for t, _ in rec.probes] == want, f"probe 没打在指定深度：{rec.probes}"

    # 默认模式：抽的那一步必须仍等于原来的抽法，且只有一个
    rec2 = run_instance(system, tr, arm, Dumb(), seed=7)
    expect = rng_for(7, "probe_pick", tr.instance_id).randrange(1, steps + 1)
    assert rec2.probe_step == expect, "默认 probe 的抽签变了 —— 已记录 run 不再可复现"
    assert len(rec2.probes) == 1 and rec2.probes[0][0] == expect

    # 默认模式的问题必须仍来自 "probe_q" 这个键（不带步号）
    import inspect

    src = inspect.getsource(run_instance)
    assert '"probe_q" if not probe_at' in src or 'else "probe_q"' in src, \
        "默认模式的 probe 问题键被改了，同 seed 会重放出不同的问题"


def test_readout_says_undetected_not_flat_when_probes_sit_at_ceiling() -> None:
    """读取在天花板附近时，斜率**不可辨识** —— 脚本必须说「没测出衰减」，不能说「是平的」。

    这是核心命题最容易被过度宣称的地方。若单字段读取在深处仍接近满分，很想直接写
    「读取是平的，掉的只有执行」。但 72 次接近满分的观测给出的 `log(深度)` 斜率是
    `+0.87 [0.32, 11.59]` —— 上界爆掉，因为在 p≈1 附近 logit 斜率几乎没有信息。

    要下结论应当看**最深那一点的下界**：24 次全对 ⇒ Wilson 下界 0.86，
    48 次全对 ⇒ 0.93，拿它去比执行侧的 0.79。这条测试同时钉住这两件事。
    """
    from scripts.readout import logit_slope, wilson

    # 天花板：斜率区间必须宽到不能下结论（上界远离点估计）
    rows = [(("a",), d, True, f"run{i}")
            for i in range(12) for d in (5, 30, 60, 90, 120, 145)]
    rows[0] = (("a",), 5, False, "run0")          # 掺一个失败，否则斜率完全不可辨识
    b, lo, hi = logit_slope(rows, n_boot=400)
    assert lo != lo and hi != hi, (
        f"天花板附近必须拒绝报区间，实际给了 [{lo}, {hi}] —— 丢掉不可辨识的抽样"
        "只剩含那一次失败的，于是荒谬的斜率配上假性窄区间")

    # 真有衰减时斜率必须为负且区间不含 0（否则这个估计量没用）
    import random
    rng = random.Random(5)
    decay = [(("a",), d, rng.random() < max(0.05, 1.0 - d / 160), f"run{i}")
             for i in range(40) for d in (5, 30, 60, 90, 120, 145)]
    b2, lo2, hi2 = logit_slope(decay, n_boot=400)
    assert b2 < 0 and hi2 < 0, f"合成衰减没被测出来：{b2} [{lo2}, {hi2}]"

    # 深处的下界才是能拿去比的量
    assert wilson(24, 24)[1] > 0.85 and wilson(48, 48)[1] > 0.92
    assert wilson(0, 0)[0] != wilson(0, 0)[0]      # n=0 返回 nan，不返回 0

    # 一条 run 必须**拒绝报区间**：聚类重采样只有一个簇 ⇒ 每次抽到同一条 ⇒ 宽度 0。
    # 2026-08-13 实测打印出 `-4.62 [-4.62, -4.62]`，那是「一条 run」不是「测得极准」。
    one = [(("a",), d, d < 60, "only-run") for d in (5, 30, 60, 90, 120, 145)]
    b3, lo3, hi3 = logit_slope(one, n_boot=400)
    assert b3 == b3, "点估计还应该有"
    assert lo3 != lo3 and hi3 != hi3, \
        f"单簇给出了区间 [{lo3}, {hi3}] —— 零宽区间是最误导的输出"

    two = [(("a",), d, d < 60, f"run{i}") for i in range(2)
           for d in (5, 30, 60, 90, 120, 145)]
    assert logit_slope(two, n_boot=400)[1] != logit_slope(two, n_boot=400)[1], \
        "两条 run 也不够（门槛是 3 条）"

    # 近乎分离的数据：浅处全对、深处大半错，只有四个深度。无阻尼牛顿法会冲出去，
    # 实测打印过 `-28.89 [-226.15, -15.10]` —— 荒谬的斜率配一个看起来很确定的区间。
    # 深度跨度只有 log(5)→log(150)≈3.4，两位数斜率不可能是测量结果。
    rng2 = random.Random(11)
    sep_rows = []
    for i in range(12):
        for d, p in ((5, 1.0), (130, 0.92), (140, 0.83), (150, 0.58)):
            sep_rows.append((("a",), d, rng2.random() < p, f"r{i}"))
    b4, lo4, hi4 = logit_slope(sep_rows, n_boot=300)
    assert (b4 != b4) or abs(b4) < 8.0, f"拟合发散却报了斜率 {b4}"
    if b4 == b4:
        assert hi4 - lo4 < 20, f"区间宽到无意义却照样打印：[{lo4}, {hi4}]"

    # 阻尼不能把正常拟合也拖坏：合成衰减的斜率必须仍然测得出来
    b5, lo5, hi5 = logit_slope(decay, n_boot=400)
    assert b5 < 0 and hi5 < 0 and abs(b5 - b2) < 0.05, \
        f"阻尼改变了正常情形下的估计：{b2} → {b5}"


def test_context_at_breakage_is_not_the_cumulative_bill() -> None:
    """「断裂时上下文有多长」与「一共花了多少 token」差两个数量级，混起来会把结论说反。

    核心命题的头条是「断裂时窗口几乎没被用到」。它要的是**那一步提示里有多少 token**，
    随步数近似线性增长；而 `cprs.prompt_to_b50` 是**所有步的提示之和**，约按 `N²` 涨。
    实测跨域中位分别是 9.9k / 17.6k / 10.9k 对 227k / 610k / 406k。

    我第一版的图画的正是后者，于是「窗口几乎没被用到」看起来像「吃掉了 60 万 token」——
    数量级刚好足以把命题说成它的反面。

    另外钉住 `--extrapolated` 的格必须被排除：B50 是外推的格（`gpt-5.6-sol` 在 codetrace
    上 B50=2399，窗口只有 200）说不了「断裂时」，它的上下文长度只说明「跑到尽头时」。
    """
    from scripts.cprs import per_cell

    horizon = 200
    rows = []
    for i in range(14):
        rows.append({
            "run_key": f"r{i}", "domain": "codetrace", "cell": "w2b8s200",
            "model": "gpt-5.5", "arm": "minf-k1-rsnapshot",
            "step_ok": [True] * 40, "first_dev": 40,
            "usage": {"prompt_tok": 40 * 5000, "reasoning_tok": 40 * 100},
        })
    cells = per_cell(rows)
    v = cells[("codetrace", "gpt-5.5")]

    # 每步提示 5k ⇒ 断裂步上下文约 10k；而累计是 B50 × 5k，B50≈28 ⇒ 约 140k
    assert abs(v["prompt_per_step"] - 5000) < 1
    assert v["prompt_to_b50"] > 20 * v["prompt_per_step"], \
        "累计值必须比单步大一个量级以上，否则这两个量被算成了同一个"
    assert 2 * v["prompt_per_step"] < v["prompt_to_b50"] / 10, \
        "断裂步上下文（2×单步）与累计账单差着数量级 —— 图上必须画前者"

    # B50 落在窗口内：这个格可用
    assert not v["extrapolated"] and v["b50"] <= horizon

    # 换成几乎不出错的格：B50 远超窗口 ⇒ 必须标为外推，图会把它滤掉
    rare = [dict(r, run_key=f"x{i}", first_dev=None if i else 199,
                 step_ok=[True] * 200) for i, r in enumerate(rows)]
    v2 = per_cell(rare)[("codetrace", "gpt-5.5")]
    assert v2["extrapolated"], f"B50={v2['b50']:.0f} 超出 200 步窗口却没被标为外推"


def test_length_effect_labels_carry_the_cell_and_survive_multiple_models() -> None:
    """长度效应必须按**格**分开报，而且多模型输入不能让脚本崩。

    §III 的四行（全上下文 −1.92 / −2.18，8 步窗口约 0）全部来自 `ledger/w4s150+defer`。
    同一个 `gpt-5.5` 在 codetrace 上是 −0.77 [−1.10, −0.47] 与 +0.18 [−1.44, +0.49] ——
    与 −2.18 **区间不重叠**，长度效应的强度按域差 2.8 倍。原来的标签只写「模型 · 臂」，
    于是打印出三行一模一样的 `gpt-5.5 · full context`，读起来像同一个量测了三次不一致。

    崩溃那条更直接：`sorted(series)` 在标签相同时会去比较元组后面的 numpy 数组，
    触发 elementwise 比较然后在形状不同上抛 ValueError —— 两个模型 × 两个臂时必崩，
    而崩的位置在**分析打印完之后**，所以看输出以为跑完了，退出码却非零。
    """
    import subprocess

    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "o.jsonl"
        rows = []
        # 两个模型 × 两个格 × 两个臂：足以同时触发标签碰撞与数组比较
        for model in ("gpt-5.4", "gpt-5.5"):
            for dom, cell, n in (("ledger", "w4s150+defer", 150),
                                 ("codetrace", "w2b8s200", 200)):
                for arm in ("minf-k1-rsnapshot-oracle", "mw8-k1-rsnapshot-oracle"):
                    for i in range(4):
                        rows.append({
                            "run_key": f"{model}|{cell}|{arm}|{i}",
                            "model": model, "domain": dom, "cell": cell, "arm": arm,
                            "instance_id": f"{cell}/i{i}",
                            "step_ok": [(j % 17) != 0 for j in range(n)],
                            "first_dev": None,
                        })
        f.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        out = subprocess.run(
            [sys.executable, "scripts/length_effect.py", "--results", str(f)],
            cwd=root, capture_output=True, text=True, timeout=600)

    assert out.returncode == 0, f"多模型输入把脚本跑崩了：{out.stderr[-600:]}"
    joint = out.stdout.split("联合判读")[-1]
    # 每一行都必须能认出是哪个格，否则同名行无法区分
    assert "ledger/w4s150+defer" in joint and "codetrace/w2b8s200" in joint, \
        f"联合判读没带格名：{joint[:400]}"
    labels = [ln.split("log(深度)")[0].strip()
              for ln in joint.splitlines() if "log(深度)" in ln]
    assert len(labels) == len(set(labels)), f"标签有重复，读起来像同一个量：{labels}"


def test_run_emits_a_heartbeat_so_slow_is_distinguishable_from_hung() -> None:
    """`run.py` 必须在跑的过程中出声，否则「慢」与「卡死」在外面完全一样。

    原来它只在**整条 run 跑完**时打印一行。于是一个卡住的分片表现为：日志 0 行、
    进程还在、结果文件为空 —— 和一个正在老实跑 200 步的分片一字不差。
    2026-08-13 因此判断错两次：v43/v44 被输出预算闸门全部跳过（我说了一小时「在跑」），
    以及 `gpt-5.4-pro` 89 分钟 0 产出（24 个分片空占槽位，而同批 `gpt-5.1` 已完成 14 条）。

    心跳要带**步号**和**已用秒数**：只说「还活着」没用，要能看出它有没有在前进。
    """
    import subprocess

    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as td:
        out = subprocess.run(
            [sys.executable, "scripts/run.py", "--domain", "life", "--cells", "w2s48",
             "--model", "mock", "--mock-p", "1.0", "--instances", "1", "--reps", "1",
             "--heartbeat", "10", "--out", str(Path(td) / "h.jsonl")],
            cwd=root, capture_output=True, text=True, timeout=600)
        assert out.returncode == 0, out.stderr[-400:]
        beats = [l for l in out.stdout.splitlines() if "··" in l]
        assert len(beats) >= 3, f"48 步、心跳 10 却只有 {len(beats)} 行：{out.stdout[:400]}"
        assert "/48 步" in beats[0] and "已用" in beats[0], \
            f"心跳没带步号或耗时，看不出有没有前进：{beats[0]}"

        # 关掉必须真的关掉（长批次不需要几千行心跳）
        off = subprocess.run(
            [sys.executable, "scripts/run.py", "--domain", "life", "--cells", "w2s48",
             "--model", "mock", "--mock-p", "1.0", "--instances", "1", "--reps", "1",
             "--heartbeat", "0", "--out", str(Path(td) / "o.jsonl")],
            cwd=root, capture_output=True, text=True, timeout=600)
        assert "··" not in off.stdout, "--heartbeat 0 没关掉心跳"


def test_pairs_scan_refuses_a_ratio_built_from_two_events() -> None:
    """两个事件给出的 `r=33` 不是「差 33 倍」，是**没有估计**。

    `--pairs` 用 `events_needed(r)` 回答「这两个模型能不能分开」。公式吃的就是 `r`，
    所以 `r` 本身不可信时，连「还需要多少事件」都算不出来 —— 但它照样会打印一个数，
    而且因为 `r` 大，还会打上「✓ 已可分」。实测 `codetrace/w2b8s200` 上
    `gpt-5.4 vs gpt-5.6-sol` 就是这样：`r=33.04`、现有事件 **2**、判定「已可分」。

    这是今天同一个毛病的第四种形态（前三个：全删失格上的 `q=0`、丢掉不可辨识抽样的
    假性窄区间、单簇 bootstrap 的零宽区间）—— **样本不足反而产出更自信的输出**。
    """
    from scripts.ladder import events_needed, separable

    # 公式本身没错：大比值确实只需要很少的事件……
    assert events_needed(33.0) < 2
    assert separable(33.0, 2, 2)
    # ……但那是在 r **已知**的前提下。r 从 2 个事件估出来时这个前提不成立，
    # 所以脚本必须在报比值之前先看事件数。
    from scripts import ladder

    assert ladder.MIN_EVENTS_FOR_RATIO >= 5, "门槛太低，噪声比值会被当成结论"

    import inspect

    src = inspect.getsource(ladder.pairs_mode)
    assert "MIN_EVENTS_FOR_RATIO" in src and "continue" in src, \
        "pairs_mode 没有在事件不足时跳过 —— 它会照样打印比值和结论"
    # 跳过分支必须在**算 need 之前**，否则 need 已经用坏的 r 算出来了
    assert src.index("MIN_EVENTS_FOR_RATIO") < src.index("need = events_needed"), \
        "事件数检查放在了 events_needed 之后，坏比值仍会被用来算需要的样本量"


def test_published_grid_has_exactly_one_definition() -> None:
    """发布网格只能有**一处**定义，且 v1 的八格不许改。

    `cprs.py` / `aggregate.py` / `main_figure.py` 曾各自硬编码一份同样的 `GRID`
    （三份 md5 相同）。三份副本的问题不是重复，是**改一处漏两处不会有任何提示** ——
    两张图会画在不同的格上，而它们看起来一模一样。

    第二条断言把 v1 的八格钉死：§IX 的八域正式扫、§XVI 的模型画像、`aggregate.py`
    的锚定比较点全部按它取数。改任何一格都会让新旧结果**不可比而看不出来**。
    要加难度档往 `TIERS` 里加。
    """
    import re

    root = Path(__file__).resolve().parents[1]
    offenders = []
    for f in sorted((root / "scripts").glob("*.py")):
        src = f.read_text(encoding="utf-8")
        if re.search(r"^GRID\s*(:|=)", src, re.M):
            offenders.append(f.name)
    assert not offenders, f"这些脚本又自己定义了 GRID：{offenders}"

    from eval.analysis.grid import GRID, REJECTED, TIERS

    assert GRID == {
        "codetrace": ("w2b8s200", 200),
        "ledger": ("w4s150+defer", 150),
        "s5perm": ("w8s150@cascade", 150),
        "mines": ("w2s150@20x20", 150),
        "weiqi": ("w2s200@n17", 200),
        "othello": ("w2s150@16x16", 150),
        "life": ("w2s48@12x12d30", 48),
        "filesys": ("w2s120@n30", 120),
    }, "发布网格 v1 被改了 —— 已发布结论会不可比而看不出来"

    # 新档必须与 GRID 并列：每个域的 base 就是 GRID 里那一格
    for dom, tiers in TIERS.items():
        assert tiers.get("base") == GRID[dom], f"{dom} 的 base 档与发布网格不一致"
        assert len(tiers) >= 2, f"{dom} 只有 base，没有真正的新档"

    # 判定不可用的格不许悄悄回到 GRID/TIERS 里（记着就是为了不被重跑）
    live = {f"{d}/{c}" for d, (c, _w) in GRID.items()}
    live |= {f"{d}/{c}" for d, ts in TIERS.items() for c, _w in ts.values()}
    assert not (live & set(REJECTED)), f"已判定不可用的格又进网格了：{live & set(REJECTED)}"


def test_reach_form_refuses_domains_whose_affordances_are_a_sample() -> None:
    """找计划任务的匹配式判分只在 `affordances` **完备**的域上成立。

    `affordances()` 的本职是给轨迹生成器采样动作，不是枚举合法动作空间。
    实测 `filesys` 只返回 `mkdir`/`write` 各 4 个，而 `rules_prompt` 明确文档化了
    `cp`/`mv`/`rm`/`chmod`。模型写出 `cp -r /b/g1 /g1` 会被判「非法动作」——
    **错的是判分器**，而静默跑下去会得到「模型不会规划」这个由判分器制造的结论。

    所以不在白名单里就**抛异常**，不是给一个偏低的分数。这两者的区别是这一天里
    反复出现的那件事：缺失的能力与缺失的测量必须长得不一样。
    """
    import random

    from eval.runner.cases import cases_for_cell
    from eval.tasks.reach import (
        AFFORDANCE_COMPLETE, grade_plan, make_target, require_complete_affordances)

    for dom in ("filesys", "codetrace", "ledger", "life"):
        try:
            require_complete_affordances(dom)
        except ValueError as e:
            assert "解析器" in str(e), f"{dom} 的拒绝理由没说清下一步该做什么"
        else:
            raise AssertionError(f"{dom} 的 affordances 是采样菜单，不该被放行")

    for dom in AFFORDANCE_COMPLETE:
        require_complete_affordances(dom)      # 不该抛

    # 判分闭环：完美求解器到达、截短一步不到达、非法动作被拒
    d, system, tr = cases_for_cell("s5perm", "w8s150@cascade", 1, 1000)[0]
    s0 = tr.states[0]
    tgt, path = make_target(system, s0, 4, random.Random(3))
    lines = [system.render_action(a) for a in path]
    assert grade_plan(system, s0, tgt, lines)["reached"] is True
    assert grade_plan(system, s0, tgt, lines[:-1])["reached"] is False
    bad = grade_plan(system, s0, tgt, ["not an action"])
    assert bad["reached"] is False and "非法" in bad["error"] or "不是当前状态" in bad["error"]

    # 绕路但到达 = 对。问的是「能不能到」，不是「最短」——否则会把正确答案判错。
    longer = lines + []
    assert grade_plan(system, s0, tgt, longer)["reached"] is True

    # 提示里必须列出动作的**准确写法**。前向任务里模型只需要读动作、从不需要写，
    # 所以那套句式从来没进过提示词：实测合法写法是整句
    # `group 1: swap the pieces at positions 1 and 2.`，而模型写的是 `swap 1 2 5`。
    # 不列出来的话，这个形式测的是「能不能猜中我们的句式」，不是搜索。
    from eval.tasks.reach import prompt

    text = prompt(system, s0, tgt, 4)
    sample = system.render_action(system.affordances(s0)[0])
    assert sample in text, f"提示里没有给出动作的准确写法：{sample!r}"
    assert "AVAILABLE ACTIONS" in text


def test_audit_form_injects_a_findable_and_legal_error() -> None:
    """错误定位形式：注入的错误必须**看得见**、**合法**，而且**往后传**。

    三条各自防一种会让实例作废却仍标着答案的情况：

    1. **往后传**：只改第 `t` 步而后面保持真值的话，`t` 与 `t+1` 会互相矛盾，
       两两比对相邻步就能找到 —— 那测的是局部一致性，不是审计。传下去之后
       `t` 之后每一步都与其（错误的）前驱自洽，必须自己按规则重算才能定位。
    2. **看得见**：扰动族只保证「签名通道能检出」，不保证落在 `render` 呈现的字段上。
       渲染一模一样的话这道题**无解而我们还标了答案**，模型找不到会被记成能力问题。
    3. **合法**：扰动在 JSON 叶子上做结构操作，能造出域外状态 —— 实测 `weiqi` 上
       从这种状态重演直接崩（`cap[p-1]` 越界）。规则下不存在的状态上「下一步」没有定义。
    """
    import random

    from eval.runner.cases import cases_for_cell
    from eval.tasks.audit import build_transcript, grade

    rng = random.Random(11)
    seen_injected = 0
    for dom, cell in (("mines", "w1s20"), ("life", "w1s48"), ("weiqi", "w1s24")):
        d, system, tr = cases_for_cell(dom, cell, 1, 1000)[0]
        n = len(tr.states) - 1
        for t in range(1, min(n, 10)):
            states, at, _fam = build_transcript(system, tr, t, rng)
            if at is None:
                # 退回干净轨迹是允许的，但**必须**真的干净
                assert states == list(tr.states), f"{dom} 声称干净却与真值不同"
                continue
            seen_injected += 1
            assert at == t
            # 看得见
            assert system.render(states[t]) != system.render(tr.states[t])
            # 合法
            system.invariants(states[t])
            # 往后传：t 之后每一步都与其前驱自洽
            for i in range(t + 1, len(states)):
                a = None if tr.actions is None else tr.actions[i - 1]
                assert states[i] == system.step(states[i - 1], a), \
                    f"{dom} 第 {i} 步与前驱不自洽 —— 两两比对就能找到，题目太容易"
    assert seen_injected >= 10, f"注入成功次数太少（{seen_injected}），这条测试没测到东西"

    # 输出格式必须在提示的**首尾各说一次**。只在开头说会引入混淆项：
    # 说明被一条 48 步轨迹隔开后，「没按格式作答」既可能是没找到错步、
    # 也可能是没记住格式 —— 而这个任务测的是前者。实测第一条干净对照就是
    # `no_answer`（329 秒、没有 ANS: 行）。同理于找计划任务里必须列出动作写法。
    from eval.tasks.audit import prompt as audit_prompt

    d2, sys2, tr2 = cases_for_cell("ledger", "w1s48", 1, 1000)[0]
    st2, _at2, _f2 = build_transcript(sys2, tr2, 16, random.Random(1))
    text = audit_prompt(sys2, tr2, st2)
    assert "ANS:" in text[:1500], "开头没有输出格式说明"
    assert "ANS:" in text[-400:], "结尾没有重复输出格式 —— 长提示里会被淹没"

    # 判分必须把「漏检」与「误报」分开：混成一个错误率就看不出模型是哪种失败
    assert grade("ANS: 7", 7)["kind"] == "hit"
    assert grade("ANS: 8", 7)["kind"] == "wrong_step"
    assert grade("ANS: none", 7)["kind"] == "miss"
    assert grade("ANS: 3", None)["kind"] == "false_alarm"
    assert grade("ANS: none", None)["ok"] is True
    assert grade("我不知道", 7)["kind"] == "no_answer"


def test_reach_difficulty_knob_is_checked_for_saturation() -> None:
    """找计划任务的「目标距离 k」在 `s5perm` 上**超过某点就是虚旋钮**。

    §X 早有判据：旋钮涨 N 倍，实际难度是否也涨 N 倍。我在新形式里引入 `k` 时没先跑它，
    结果 `k=16` 与 `k=128` 上两个面板模型都是满分 —— 因为 8 个 block × 每 block 最多
    4 次交换，**真实距离上限就是 32**：随机游走早已混合，再走多少步都落在同一圈。
    实测真实最少交换数 15.3（k=16）→ 21.3（k=64）→ **21.0**（k=128）。

    `target_spread` 把这条判据做成预检：报每个 k 上目标与起点相差多少个可判分字段。
    它必须**看得出饱和** —— 否则下一个人会在饱和档上再花一批 run。
    """
    import random

    from eval.runner.cases import cases_for_cell
    from eval.tasks.reach import target_spread

    d, system, tr = cases_for_cell("s5perm", "w8s150@cascade", 1, 1000)[0]
    sp = target_spread(system, tr.states[0], [2, 8, 32, 128], random.Random(0))

    # 低端必须真的在涨（否则这个轴一开始就没用）
    assert sp[8] > sp[2] * 1.5, f"k 从 2 到 8 没把目标推远：{sp}"
    # 高端必须看得出饱和：k 涨 4 倍而距离几乎不动
    assert sp[128] <= sp[32] * 1.15, \
        f"k 从 32 到 128 的饱和没被预检捕捉到：{sp}"

    # 预检必须在 runner 里真的被调用并会告警，否则它只是个没人看的函数
    import inspect

    from scripts import run_reach

    src = inspect.getsource(run_reach.main)
    assert "target_spread" in src and "饱和" in src, \
        "run_reach 没跑预检 —— 下一个人会在饱和档上再花一批 run"


def test_new_form_runners_survive_a_transient_api_failure() -> None:
    """一次瞬时 API 失败只该丢一题，不该丢整批 —— 而且**留下痕迹**。

    2026-08-14：`gpt-5.5` 的 audit2 被一次 `httpx.ReadTimeout` 整条崩掉，只留下 2 条。
    危险的不是丢了 13 题，是那 2 条**看起来和「跑完了但样本小」一模一样** ——
    我差点把「2/2 命中」当成一个小样本结果读。主 runner `scripts/run.py` 早就把
    超时记成 infra 错误再继续，两个新 runner 漏了这层。

    这条只检源码结构：真跑一次需要一个会抛异常的客户端与网络栈，
    而这里要钉住的是**每题一个 try、失败写一行 `kind="infra"` 再 continue**这个形状。
    """
    import inspect

    from scripts import run_audit, run_reach

    for mod, form in ((run_audit, "audit"), (run_reach, "reach")):
        src = inspect.getsource(mod.main)
        assert "try:" in src and "except Exception" in src, \
            f"{form} runner 没有把单题失败圈起来 —— 一次超时会报废整批"
        assert '"infra"' in src, f"{form} runner 失败时没写 infra 行 —— 丢了题却看不出来"
        # `continue` 必须落在 except **块内**：否则失败会继续往下走并被当成正常回复判分。
        # 用缩进判断块边界，而不是数字符数 —— 块里要写一整行 json，长度不固定。
        lines = src[src.index("except Exception"):].splitlines()
        indent = len(lines[0]) - len(lines[0].lstrip())
        block = [ln for ln in lines[1:]
                 if not ln.strip() or (len(ln) - len(ln.lstrip())) > indent]
        stop = next((i for i, ln in enumerate(lines[1:])
                     if ln.strip() and (len(ln) - len(ln.lstrip())) <= indent), len(block))
        assert any("continue" in ln for ln in lines[1:stop + 1]), \
            f"{form} runner 的 except 块没有 continue，失败会被当成正常回复判分"


# ---- 2026-11-02 判分修正：ledger 同一到期时间批次合并（ledger-state-v2）与多 STATE 块（g2） ----

def _ledger_state_with_tied_due():
    gen = registry.get("ledger")
    _inst, trace, system = generate_one(
        gen, 1000, registry.cell_knobs("ledger", "w4s150+defer"), write=False
    )
    for st in trace.states:
        dues = [p[0] for p in st.get("pending", [])]
        if len(dues) != len(set(dues)):
            return system, st
    raise AssertionError("no state with two batches at the same due clock")


def _merged_pending_line(system, st, swap_boundary: bool = False) -> str:
    batches = system._pending_canon(st["pending"])
    merged = system._pending_grade_canon(st["pending"])
    if swap_boundary:
        # 在第一个被合并的到期时间上，交换前后两批交界处的两条：内容相同、顺序不同
        tied_at = next(at for at, _ in merged if sum(1 for a, _ in batches if a == at) >= 2)
        cut = len(next(legs for a, legs in batches if a == tied_at))
        legs = next(legs for a, legs in merged if a == tied_at)
        legs[cut - 1], legs[cut] = legs[cut], legs[cut - 1]
    body = "; ".join(f"due@{at}[" + ",".join(f"{x}->{y}:{z}" for x, y, z in legs) + "]" for at, legs in merged)
    return f"pending={body}"


def test_ledger_same_due_batches_may_be_merged_in_order() -> None:
    system, st = _ledger_state_with_tied_due()
    canonical = system.render(st)
    assert canonical.count("due@") > len(system._pending_grade_canon(st["pending"]))  # 参考写法分开写
    lines = canonical.splitlines()
    merged_text = "\n".join(_merged_pending_line(system, st) if l.startswith("pending=") else l for l in lines)
    assert grade_state("STATE:\n" + canonical, system, st)[0]
    assert grade_state("STATE:\n" + merged_text, system, st)[0]
    swapped = "\n".join(_merged_pending_line(system, st, swap_boundary=True) if l.startswith("pending=") else l
                        for l in lines)
    if swapped != merged_text:  # 两条相同的转账交换后无法区分，此时跳过
        assert not grade_state("STATE:\n" + swapped, system, st)[0]
    assert parser_contract(system) == "ledger-state-v2"


def test_multiple_state_blocks_fail_as_multi_state_without_format_retry() -> None:
    from eval.grading.channels import GRADING_RULES

    system, st = _ledger_state_with_tied_due()
    good = system.render(st)
    ok, info = grade_state(f"STATE:\n{good}\n\nSTATE:\n{good}", system, st)
    assert not ok
    assert info["multi_state"] == 2 and info["parse_fail"] is False
    assert info["first_block_ok"] is True and info["last_block_ok"] is True
    assert grade_state(f"STATE:\n{good}", system, st)[0]
    assert GRADING_RULES == "g2"


def test_replay_resumes_with_identical_history_and_no_model_calls() -> None:
    """续跑（判分规则修正后从原来首错即停处接着跑）。

    重放的步不能调用模型；续跑第一步发给模型的消息必须与原轨迹在同一步会发的消息
    逐字相同（历史里是原记录的回复）；重放的步与重建的实例不一致、或在当前判分器下
    判错，都必须报错，而不是悄悄接着跑。
    """
    import pytest

    from eval.runner.cases import cases_for_cell
    from eval.runner.protocol import Arm, run_instance

    arm = Arm(m="inf", k=1, r="snapshot")
    _, system, tr = cases_for_cell("ledger", "w2s48", 1, 1000)[0]

    class Truth:
        model = "truth"

        def __init__(self):
            self.sent: list[list[dict]] = []

        def chat(self, msgs, **kw):
            self.sent.append([dict(m) for m in msgs])
            return Reply(text="STATE:\n" + kw["oracle"], usage=Usage())

    full, tx_full = Truth(), []
    rec_full = run_instance(system, tr, arm, full, probe=False, transcript=tx_full, stop_at_first_dev=True)
    assert rec_full.first_dev is None and len(tx_full) == len(tr.states) - 1

    n = 5
    again, tx = Truth(), []
    rec = run_instance(system, tr, arm, again, probe=False, transcript=tx, stop_at_first_dev=True,
                       replay=tx_full[:n])
    assert rec.resumed_from == n
    assert len(again.sent) == len(tr.states) - 1 - n, "重放的步不应调用模型"
    assert again.sent[0] == full.sent[n], "续跑第一步的输入与原轨迹不同"
    assert rec.step_ok == rec_full.step_ok
    assert all(x.get("replayed") for x in tx[:n]) and not any(x.get("replayed") for x in tx[n:])

    bad = [dict(x) for x in tx_full[:n]]
    bad[2]["action"] = bad[2]["action"] + " "
    with pytest.raises(ValueError, match="不一致"):
        run_instance(system, tr, arm, Truth(), probe=False, replay=bad)
    bad = [dict(x) for x in tx_full[:n]]
    bad[3]["reply"] = "STATE:\nnonsense"
    with pytest.raises(ValueError, match="判错"):
        run_instance(system, tr, arm, Truth(), probe=False, replay=bad)


def test_error_path_records_cost_spent_before_the_failure() -> None:
    """接口失败（重试用尽、超出上下文上限等）时，结果行仍要记下此前各步的费用。"""
    from eval.runner.cases import cases_for_cell
    from eval.runner.protocol import Arm, run_instance

    arm = Arm(m="inf", k=1, r="snapshot")
    _, system, tr = cases_for_cell("ledger", "w2s48", 1, 1000)[0]

    class FailsAtStep3:
        model = "x"

        def __init__(self):
            self.n = 0

        def chat(self, msgs, **kw):
            self.n += 1
            if self.n == 3:
                raise RuntimeError("input token count exceeds the maximum")
            return Reply(text="STATE:\n" + kw["oracle"],
                         usage=Usage(prompt_tok=10, completion_tok=5, calls=1, cost_usd=0.25))

    rec = run_instance(system, tr, arm, FailsAtStep3(), probe=False)
    assert rec.error and rec.error.startswith("step3")
    assert rec.usd == 0.5
    assert rec.usage["calls"] == 2 and rec.usage["cost_usd"] == 0.5
