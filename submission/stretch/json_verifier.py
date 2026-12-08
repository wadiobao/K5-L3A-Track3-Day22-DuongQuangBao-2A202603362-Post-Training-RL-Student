"""Strict JSON verifier for the optional net_quantity output exercise."""

import json
import re


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def verify_net_quantity_json(text: str, answer: str) -> float:
    """Return 1.0 only for JSON containing the exact integer answer.

    The top-level value must be an object with an integer `net_quantity`.
    Duplicate keys and non-standard JSON constants are rejected. Booleans,
    floats, strings, and non-canonical answer strings do not count as integers.
    """
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    if not re.fullmatch(r"0|-[1-9][0-9]*|[1-9][0-9]*", answer):
        return 0.0
    try:
        value = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (json.JSONDecodeError, ValueError):
        return 0.0
    if not isinstance(value, dict) or type(value.get("net_quantity")) is not int:
        return 0.0
    return 1.0 if str(value["net_quantity"]) == answer else 0.0
