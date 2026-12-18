"""Strict input checks shared by the use-case modules.

Every checker raises ``TypeError`` for a value of the wrong type and
``ValueError`` for a value of the right type that is out of range or malformed.
Only plain lists or tuples are accepted as record collections, so a one-shot
generator can never be half-consumed by a failed validation.
"""
import re

_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,63}")


def require_sequence(value, name):
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple, got {type(value).__name__}")
    return tuple(value)


def require_record(value, name, required, optional=()):
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a dict, got {type(value).__name__}")
    for key in value:
        if not isinstance(key, str):
            raise TypeError(f"{name} has a non-string key {key!r}")
    keys = set(value)
    missing = sorted(set(required) - keys)
    if missing:
        raise ValueError(f"{name} is missing {', '.join(missing)}")
    unknown = sorted(keys - set(required) - set(optional))
    if unknown:
        raise ValueError(f"{name} has unknown field(s) {', '.join(unknown)}")
    return value


def require_id(value, name):
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}")
    if not _ID_PATTERN.fullmatch(value):
        raise ValueError(f"{name} must be 1-64 characters of letters, digits, '.', '_', ':' "
                         f"or '-' without whitespace, got {value!r}")
    return value


def require_int(value, name, low, high):
    # bool is a subclass of int; floats (including NaN and infinity) are rejected outright.
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}, got {value}")
    return value


def require_bool(value, name):
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def require_choice(value, name, choices):
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}")
    if value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(choices)}, got {value!r}")
    return value


def require_unique(values, name):
    seen = set()
    for value in values:
        if value in seen:
            raise ValueError(f"Duplicate {name} {value!r}")
        seen.add(value)
