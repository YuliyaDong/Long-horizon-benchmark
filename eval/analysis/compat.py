"""Fail-closed compatibility checks for result aggregation."""

from __future__ import annotations

from collections import defaultdict


FIELDS = ("config_id", "difficulty_spec_id", "eval_commit", "parser_contract")


def assert_compatible_groups(rows: list[dict]) -> None:
    """Reject silent pooling of different protocols, tasks, or evaluator code.

    Legacy rows may all omit a field and remain analyzable together.  Mixing a
    missing legacy value with a schema-v3 value is intentionally rejected: the
    absence of evidence is not evidence that the configurations match.
    """
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        key = (
            row.get("category") or row.get("domain"),
            row.get("cell"),
            row.get("model"),
            row.get("arm") or row.get("record_kind"),
        )
        groups[key].append(row)
    for key, part in groups.items():
        for field in FIELDS:
            values = {row.get(field) for row in part}
            if len(values) > 1:
                shown = sorted("<missing>" if value is None else str(value) for value in values)
                raise ValueError(
                    f"incompatible result pool {key}: {field} has {shown}; "
                    "analyze each configuration/spec/commit separately"
                )
