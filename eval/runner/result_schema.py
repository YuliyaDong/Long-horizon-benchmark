"""Fail-closed validation and parser provenance for evaluation result rows."""

from __future__ import annotations

import re
from typing import Any


RESULT_SCHEMA_VERSION = 3
_HEX64 = re.compile(r"^[0-9a-f]{64}$")

_REQUIRED_V3 = {
    "schema_version",
    "eval_commit",
    "batch_id",
    "config",
    "config_id",
    "model",
    "category",
    "domain",
    "cell",
    "instance_id",
    "seed",
    "generator_version",
    "trace_sha256",
    "difficulty_spec_id",
    "workload_profile_id",
    "steps",
    "steps_requested",
    "steps_realized",
    "steps_observed",
    "rep",
    "completion_status",
    "model_status",
    "infra_status",
    "parser_contract",
}

_COMPLETION = {"complete", "interrupted", "filtered", "budget_exhausted"}
_MODEL = {"correct", "incorrect", "unparseable", "not_scored", "not_observed"}
_INFRA = {"ok", "retry_succeeded", "failed"}


def parser_contract(system: Any) -> str:
    """Return a stable parser contract identifier included in config IDs."""
    domain = str(getattr(system, "domain", "unknown"))
    version = str(getattr(system, "state_parser_version", "1"))
    return f"{domain}-state-v{version}"


def validate_result_row(row: dict[str, Any]) -> None:
    """Reject incomplete schema-v3 rows before an artifact can be committed.

    Legacy rows remain readable.  New v3 rows must carry enough provenance to
    replay their task and identify the exact parser contract; field presence
    alone is insufficient for the three content-addressing fields.
    """
    if row.get("schema_version") != RESULT_SCHEMA_VERSION:
        return

    missing = sorted(_REQUIRED_V3 - set(row))
    if missing:
        raise ValueError(f"schema-v3 result missing fields: {missing}")

    required_text = (
        "eval_commit", "config_id", "model", "category", "domain", "cell",
        "instance_id", "generator_version", "difficulty_spec_id",
        "workload_profile_id", "parser_contract",
    )
    empty = [name for name in required_text if not str(row.get(name) or "").strip()]
    if empty:
        raise ValueError(f"schema-v3 result has empty fields: {empty}")
    if not isinstance(row.get("config"), dict):
        raise ValueError("schema-v3 result config must be an object")
    if row["config"].get("parser_contract") != row["parser_contract"]:
        raise ValueError("schema-v3 parser_contract must match config")

    seed = row.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("schema-v3 result seed must be an integer")
    trace = str(row.get("trace_sha256") or "")
    if not _HEX64.fullmatch(trace):
        raise ValueError("schema-v3 result trace_sha256 must be 64 lowercase hex characters")

    for name in ("steps", "steps_requested", "steps_realized", "steps_observed", "rep"):
        value = row.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"schema-v3 result {name} must be a non-negative integer")
    if row["steps_requested"] != row["steps_realized"] or row["steps"] != row["steps_realized"]:
        raise ValueError("schema-v3 result requires steps == requested == realized")
    if row["steps_observed"] > row["steps_realized"]:
        raise ValueError("schema-v3 result observed steps exceed realized steps")

    if row["completion_status"] not in _COMPLETION:
        raise ValueError(f"unsupported completion_status: {row['completion_status']!r}")
    if row["model_status"] not in _MODEL:
        raise ValueError(f"unsupported model_status: {row['model_status']!r}")
    if row["infra_status"] not in _INFRA:
        raise ValueError(f"unsupported infra_status: {row['infra_status']!r}")

    kind = row.get("record_kind", "trajectory")
    if kind == "position_step":
        if not isinstance(row.get("position"), int) or not 1 <= row["position"] <= row["steps"]:
            raise ValueError("schema-v3 position result requires position within the trajectory")
    elif not str(row.get("arm") or "").strip():
        raise ValueError("schema-v3 trajectory result requires arm")
