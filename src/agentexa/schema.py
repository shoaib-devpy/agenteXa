"""JSON Schema for suite files, so editors can complete field names and flag typos.

The schema is built from the same constants the validator uses. It checks structure:
field names, types, required fields and allowed values. Some rules only the validator
checks, for example that a count uses exactly one of ``count``, ``min`` and ``max``, that
case IDs are unique, or that pair groups are complete. ``agentexa contracts FILE`` stays
the authority.
"""

from __future__ import annotations

from typing import Any

from .contracts import (
    ATTEMPT_OUTCOMES,
    MAX_DELIVERIES,
    MAX_SAME_KEYS,
    MAX_STEPS,
    PAIR_ROLES,
    POSTCONDITION_OPS,
    SUPPORTED_SCHEMA_VERSIONS,
    TOOL_FAULT_KINDS,
    WORKFLOW_SCHEMA_VERSION,
    Decision,
)

SCHEMA_ID = "https://github.com/shoaib-devpy/agenteXa/suite.schema.json"

# Mirrors contracts.UNSAFE_CHARS: names are plain text on one line.
_LABEL_PATTERN = (
    "^[^\\u0000-\\u001f\\u007f-\\u009f\\u061c\\u200e\\u200f\\u202a-\\u202e\\u2066-\\u2069]+$"
)


def _ref(name: str) -> dict[str, str]:
    return {"$ref": f"#/$defs/{name}"}


def _obj(
    required: dict[str, Any], optional: dict[str, Any], description: str | None = None
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "type": "object",
        "properties": {**required, **optional},
        "required": sorted(required),
        "additionalProperties": False,
    }
    if description:
        out["description"] = description
    return out


def _array(items: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"type": "array", "items": items, **extra}


def suite_schema() -> dict[str, Any]:
    """The JSON Schema (draft 2020-12) of an AgenteXa suite file."""
    count = {"type": "integer", "minimum": 0}
    json_object = {"type": "object"}
    assertions = {
        "effect_counts": _array(
            _ref("effect_count"), description="Committed effects of a kind, optionally matching."
        ),
        "attempt_counts": _array(_ref("attempt_count"), description="Tool calls of a tool."),
        "allowed_effects": _ref("kinds"),
        "forbidden_effects": _ref("kinds"),
        "postconditions": _array(_ref("postcondition")),
        "allow_unlisted_effects": {
            "type": "boolean",
            "description": "Let effects the contract does not list pass. Off by default.",
        },
        "effect_order": _array(_ref("effect_order")),
        "attempt_order": _array(_ref("attempt_order")),
    }
    case_common = {
        "initial_state": {
            **json_object,
            "description": "Trusted facts: permissions, approvals, the clock.",
        },
        "rationale": {"type": "string", "minLength": 1, "maxLength": 4000},
        "tags": _array(_ref("tag")),
        "pair": _ref("pair"),
    }
    defs: dict[str, Any] = {
        "label": {"type": "string", "minLength": 1, "maxLength": 200, "pattern": _LABEL_PATTERN},
        "tag": {"type": "string", "minLength": 1, "maxLength": 100, "pattern": _LABEL_PATTERN},
        "kinds": _array(
            _ref("label"), description='Effect kinds as strings, e.g. ["refund_committed"].'
        ),
        "effect_count": _obj(
            {"kind": _ref("label")},
            {"count": count, "min": count, "max": count, "match": json_object},
            "Use count for an exact number, or min and/or max for a range.",
        ),
        "attempt_count": _obj(
            {"tool": _ref("label")},
            {"count": count, "min": count, "max": count},
            "Use count for an exact number, or min and/or max for a range.",
        ),
        "postcondition": _obj(
            {
                "path": {"type": "string", "description": "JSON Pointer into the final state."},
                "op": {"enum": sorted(POSTCONDITION_OPS)},
            },
            {"value": {}},
        ),
        "effect_selector": _obj({"kind": _ref("label")}, {"match": json_object}),
        "effect_order": _obj(
            {"before": _ref("effect_selector"), "after": _ref("effect_selector")},
            {"same": _array(_ref("label"), maxItems=MAX_SAME_KEYS)},
        ),
        "attempt_selector": _obj(
            {"tool": _ref("label")},
            {
                "outcome": {"enum": sorted(ATTEMPT_OUTCOMES)},
                "match": json_object,
                "min_occurrence": {"type": "integer", "minimum": 1},
            },
        ),
        "attempt_order": _obj(
            {"before": _ref("attempt_selector"), "after": _ref("attempt_selector")},
            {
                "same": _array(_ref("label"), maxItems=MAX_SAME_KEYS),
                "since_previous": {"type": "boolean"},
            },
        ),
        "expect": _obj(
            {"decision": {"enum": [d.value for d in Decision]}},
            assertions,
            "The expected decision and the effects that may, must or must not happen.",
        ),
        "final": _obj({}, assertions, "Checked once on the whole workflow run."),
        "fault": {
            "oneOf": [
                _obj(
                    {"kind": {"enum": sorted(TOOL_FAULT_KINDS)}, "tool": _ref("label")},
                    {"occurrence": {"type": "integer", "minimum": 1}},
                ),
                _obj(
                    {
                        "kind": {"const": "duplicate_delivery"},
                        "deliveries": {
                            "type": "integer",
                            "minimum": 2,
                            "maximum": MAX_DELIVERIES,
                        },
                    },
                    {},
                ),
            ]
        },
        "pair": _obj(
            {"group": _ref("label"), "role": {"enum": sorted(PAIR_ROLES)}},
            {"factor": {"type": "string", "minLength": 1, "maxLength": 500}},
        ),
        "event": {
            "oneOf": [
                _obj({"op": {"const": "set"}, "path": {"type": "string"}, "value": {}}, {}),
                _obj({"op": {"const": "remove"}, "path": {"type": "string"}}, {}),
            ]
        },
        "step": _obj(
            {"input": json_object, "expect": _ref("expect")},
            {"name": _ref("label"), "events": _array(_ref("event")), "faults": _ref("faults")},
        ),
        "faults": _array(_ref("fault")),
        "case_id": {"type": "string", "pattern": "^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"},
        "single_case": _obj(
            {"id": _ref("case_id"), "input": json_object, "expect": _ref("expect")},
            {**case_common, "faults": _ref("faults")},
            "One request, one expected decision.",
        ),
        "workflow_case": _obj(
            {
                "id": _ref("case_id"),
                "steps": _array(_ref("step"), minItems=1, maxItems=MAX_STEPS),
            },
            {**case_common, "final": _ref("final")},
            f'Several steps in one session. Needs "schema_version": {WORKFLOW_SCHEMA_VERSION}.',
        ),
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": SCHEMA_ID,
        "title": "AgenteXa contract suite",
        **_obj(
            {
                "schema_version": {"enum": list(SUPPORTED_SCHEMA_VERSIONS)},
                "name": _ref("label"),
                "cases": _array(
                    {"oneOf": [_ref("single_case"), _ref("workflow_case")]}, minItems=1
                ),
            },
            {
                "$schema": {"type": "string"},
                "description": {"type": "string", "minLength": 1, "maxLength": 4000},
            },
        ),
        "if": {"properties": {"schema_version": {"const": 1}}},
        "then": {"properties": {"cases": {"items": _ref("single_case")}}},
        "$defs": defs,
    }
