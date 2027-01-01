"""Shared helpers for turning malformed input into one-line messages that name their file."""

import json
import math
import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import TypeVar

from pydantic import ValidationError

if sys.version_info >= (3, 12):
    from typing import TypedDict as TypedDict
else:  # pydantic reads `typing.TypedDict` only from Python 3.12 on, and a caller may hand these types to it
    from typing_extensions import TypedDict as TypedDict


def _restored(cls: type[BaseException], args: tuple) -> BaseException:
    return cls.__new__(cls, *args)


class PicklableError:
    """First base of an exception whose constructor takes more than its message, or adds words to it:
    `pickle` and `copy` then give it back with its type, message and attributes, without calling the
    constructor.

    Python rebuilds an exception by calling its class with `args`, which holds the finished message
    alone. A constructor that needs more fails there, and in a process pool that breaks every task.
    As for any Python exception, what a subclass keeps in `__slots__` is not carried."""

    def __reduce__(self):
        return _restored, (type(self), self.args), self.__dict__


_E = TypeVar("_E", bound=BaseException)


def advised(error: _E, key: str, advice: str, **values: str) -> _E:
    """`error`, remembering that its message ends with `advice`, which names Python arguments, and that
    a command says the same in its own options under `key` (`reworded`). `values` are what that needs."""
    error._s1ops_advice = (key, advice, values)  # type: ignore[attr-defined]
    return error


def reworded(message: str, error: BaseException, words: Mapping[str, str]) -> str:
    """`message`, which ends as `error`'s does, with its advice in `words`. The error is not changed,
    and a message without such advice comes back as it is."""
    key, advice, values = getattr(error, "_s1ops_advice", ("", "", {}))
    if not advice or not message.endswith(advice):
        return message
    return message.removesuffix(advice) + words[key].format(**values)


def require_posix(feature: str) -> None:
    """Refuse a feature that rests on POSIX file locks or modes, before it creates anything."""
    if os.name != "posix":
        raise OSError(f"{feature} requires a local POSIX filesystem (macOS, Linux or WSL2)")


def pydantic_errors(error: ValidationError) -> list[str]:
    out = []
    for e in error.errors(include_url=False):
        loc = ".".join(str(part) for part in e["loc"]) or "(root)"
        out.append(f"{loc}: {e['msg']}")
    return out


# Text read with errors="surrogateescape" holds a lone surrogate in this range exactly where the
# bytes were not UTF-8; valid UTF-8 never decodes to one (a JSON "\udc80" escape is ASCII text).
UNDECODABLE = re.compile("[\udc80-\udcff]")


class _NonFinite(Exception):
    pass


def _non_finite(name: str) -> float:
    raise _NonFinite(name)


def _in_range(text: str) -> float:
    value = float(text)
    if math.isinf(value):
        raise _NonFinite(text if len(text) <= 40 else f"{text[:40]}...")
    return value


def read_json_file(path: str | Path, error: type[ValueError] = ValueError) -> object:
    """The JSON document in `path`. A malformed file raises `error` with a message that starts
    with the path: invalid UTF-8, invalid JSON, or a non-finite constant (`NaN`, `Infinity`),
    which Python's `json` accepts but JSON does not, an integer past Python's digit limit, or
    nesting too deep for the decoder. An unreadable file raises its `OSError`."""
    with open(path, "rb") as f:
        data = f.read()
    return read_json_bytes(data, path, error)


def read_json_bytes(data: bytes, path: str | Path, error: type[ValueError] = ValueError, *, refuse_overflow: bool = False) -> object:
    """`read_json_file` over bytes already read from `path`, for a caller that also hashes them:
    a FIFO has only the one read. `refuse_overflow` also refuses a number such as `1e400`, which Python reads as
    infinity, wherever it is; without it only a field that is validated does."""
    try:
        return json.loads(data.decode("utf-8"), parse_constant=_non_finite, parse_float=_in_range if refuse_overflow else None)
    except UnicodeDecodeError as e:
        raise error(f"{path}: not valid UTF-8: {e}") from None
    except _NonFinite as e:
        raise error(f"{path}: non-finite number {e} is not valid JSON") from None
    except ValueError as e:  # JSONDecodeError, or the decoder's integer-digit limit
        raise error(f"{path}: not valid JSON: {e}") from None
    except RecursionError:
        raise error(f"{path}: not valid JSON: nested too deeply") from None
