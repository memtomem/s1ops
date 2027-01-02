"""Every public exception comes back from pickle and `copy` as it was: type, message, attributes. One
that cannot be loaded, raised in a worker process, breaks the whole pool instead of failing its task."""

from __future__ import annotations

import copy
import importlib
import inspect
import multiprocessing
import pickle
import pkgutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

import s1ops
from s1ops.bridges.logprobs import LogprobsError
from s1ops.cli import CliError
from s1ops.contracts.snapshots import StoreError
from s1ops.contracts.records import RecordBuildError, RecordError, parse_record
from s1ops.improve.calibrate import FitApplyError
from s1ops.improve.holdout import HeldOutItemError
from s1ops.improve.labelaudit import LabelPatchError, SheetInputError
from s1ops.improve.tune import NoCutoffError
from s1ops.monitor.drift import DriftInputError
from s1ops.monitor.runner import BackendError
from s1ops.registry import RegistryError
from s1ops.runtime.combined import SourceAnswerError
from s1ops.runtime.routing import RoutingInputError

RECORD = parse_record(
    {
        "schema": "s1-record/1", "dataset": "d", "item_id": "i", "question_id": "q-0000000000000001", "primitive": "noul",
        "model_requested": "m", "model_served": "m", "p": 0.5,
    },
    7,
)

# One of each exception with a constructor of its own, every argument given.
MADE = [
    CliError("m", 3),
    LogprobsError("low_mass", "m"),
    RecordError(3, "m"),
    RecordError(3, "m", Path("r.jsonl")),
    RecordBuildError("m"),
    FitApplyError(RECORD, "in_sample", "m"),
    HeldOutItemError(3, "r.jsonl", "m"),
    SheetInputError("m", "question", True),
    LabelPatchError("m", "key"),
    NoCutoffError(0.25, True, 0.05, 3),
    DriftInputError(3, "m", "reference"),
    BackendError("timeout", sent=None, retryable=True, retry_after_s=1.5, usage_usd=0.25),
    RegistryError("busy", "m"),
    StoreError("busy", "m"),
    SourceAnswerError("source_missing", "m", "gave no answer"),
    RoutingInputError(3, "m", None, "r.jsonl"),
    RoutingInputError(3, "m", path="r.jsonl").with_side("current"),
]


def _public_exceptions() -> set[type]:
    found = set()
    for module in pkgutil.walk_packages(s1ops.__path__, "s1ops."):
        if module.name.rpartition(".")[2] == "__main__":
            continue
        for value in vars(importlib.import_module(module.name)).values():
            if inspect.isclass(value) and issubclass(value, Exception) and value.__module__.startswith("s1ops.") and not value.__name__.startswith("_"):
                found.add(value)
    return found


def _with_own_constructor() -> set[type]:
    return {c for c in _public_exceptions() if any("__init__" in vars(base) for base in c.__mro__ if base.__module__.startswith("s1ops."))}


def _same(again: BaseException, error: BaseException) -> None:
    assert type(again) is type(error) and again is not error
    assert str(again) == str(error) and again.args == error.args and vars(again) == vars(error)


def test_every_exception_with_a_constructor_of_its_own_is_tried():
    assert _with_own_constructor() == {type(e) for e in MADE}


@pytest.mark.parametrize("error", MADE, ids=lambda e: type(e).__name__)
def test_an_exception_comes_back_as_it_was(error):
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        _same(pickle.loads(pickle.dumps(error, protocol)), error)
    _same(copy.copy(error), error)
    _same(copy.deepcopy(error), error)


def test_an_exception_without_a_constructor_of_its_own_comes_back_too():
    plain = _public_exceptions() - _with_own_constructor()
    assert plain
    for cls in plain:
        error = cls("m")
        error.path = "set after it was made"
        _same(pickle.loads(pickle.dumps(error)), error)


class CallerError(RecordError):
    """A caller's own subclass, with another constructor again."""

    def __init__(self, tenant: str, line: int) -> None:
        super().__init__(line, f"bad for {tenant}")
        self.tenant = tenant


def test_a_caller_s_subclass_and_an_added_note_come_back():
    error = CallerError("t", 4)
    error.add_note("while reading the nightly file")
    again = pickle.loads(pickle.dumps(error))
    _same(again, error)
    assert again.__notes__ == ["while reading the nightly file"] and again.tenant == "t"


def test_a_record_refused_in_a_worker_fails_its_own_task_only():
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        refused, good = pool.submit(parse_record, {}, 3), pool.submit(parse_record, RECORD.raw, 7)
        with pytest.raises(RecordError, match="^line 3: ") as raised:
            refused.result(timeout=60)
        assert raised.value.line == 3 and raised.value.path is None
        assert good.result(timeout=60).item_id == "i"
