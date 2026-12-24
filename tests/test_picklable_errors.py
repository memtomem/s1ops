"""Every public exception of the package survives pickling and copying: a worker process hands its exception
to the parent that way, and one that cannot be rebuilt there breaks the whole pool (#322)."""

from __future__ import annotations

import copy
import importlib
import inspect
import pickle
import pkgutil
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pytest

import s1ops
from s1ops.contracts.records import RecordError, build_record, parse_record, read_records

ARGUMENTS = {
    "line": 3, "message": "bad", "path": Path("a b.jsonl"), "reason": "bad", "record": None, "kind": "in_sample", "side": "current",
    "source": "sheet", "many_questions": True, "code": 2, "error_code": "http_503", "sent": None, "retryable": True,
    "retry_after_s": 1.5, "usage_usd": 0.01,
}


def _exceptions() -> list[type[Exception]]:
    found = {}
    for module in pkgutil.walk_packages(s1ops.__path__, "s1ops."):
        for value in vars(importlib.import_module(module.name)).values():
            if isinstance(value, type) and issubclass(value, Exception) and value.__module__.startswith("s1ops") and not value.__name__.startswith("_"):
                found[f"{value.__module__}.{value.__name__}"] = value
    return [found[name] for name in sorted(found)]


def _made(cls: type[Exception]) -> Exception:
    if cls.__init__ in (Exception.__init__, ValueError.__init__, RuntimeError.__init__):
        return cls("bad")
    record = parse_record({"schema": "s1-record/1", "primitive": "noul", "question_id": "q", "item_id": "i", "model_requested": "m",
                           "model_served": "m", "p": 0.5}, line=3)
    values = {name: record if name == "record" else ARGUMENTS[name] for name in list(inspect.signature(cls.__init__).parameters)[1:]}
    signature = inspect.signature(cls.__init__).parameters
    keyword = {n: v for n, v in values.items() if signature[n].kind is inspect.Parameter.KEYWORD_ONLY}
    return cls(*(v for n, v in values.items() if n not in keyword), **keyword)


AGAIN = [
    *(pytest.param(lambda e, p=p: pickle.loads(pickle.dumps(e, p)), id=f"pickle-{p}") for p in range(pickle.HIGHEST_PROTOCOL + 1)),
    pytest.param(copy.copy, id="copy"),
    pytest.param(copy.deepcopy, id="deepcopy"),
]


@pytest.mark.parametrize("cls", _exceptions(), ids=lambda cls: cls.__name__)
@pytest.mark.parametrize("again", AGAIN)
def test_an_exception_comes_back_as_it_was(cls, again) -> None:
    error = _made(cls)
    error.add_note("while reading the canary")
    back = again(error)
    assert type(back) is cls and back is not error
    assert (str(back), back.args, vars(back)) == (str(error), error.args, vars(error))


def test_a_refusal_made_by_the_package_comes_back_whole(tmp_path) -> None:
    path = tmp_path / "records.jsonl"
    path.write_text("{}\n", encoding="utf-8")
    with pytest.raises(RecordError) as read:
        read_records(path)
    with pytest.raises(RecordError) as built:
        build_record(item_id="i", question_id="q", primitive="noul", model_requested="m", model_served="m", answer={"p": 2})
    for error in (read.value, built.value):
        back = pickle.loads(pickle.dumps(error))
        assert (type(back), str(back), back.line, back.reason, back.path) == (type(error), str(error), error.line, error.reason, error.path)


@pytest.mark.parametrize("again", AGAIN)
def test_an_attribute_that_holds_the_exception_itself_still_does(again) -> None:
    error = RecordError(3, "bad")
    error.held = [error]
    back = again(error)
    assert back.held[0] is (error if again is copy.copy else back)


def _task(n: int) -> int:
    if n == 0:
        raise RecordError(3, "bad", "records.jsonl")
    return n


def test_one_refusal_does_not_break_a_process_pool() -> None:
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(_task, n) for n in range(3)]
        with pytest.raises(RecordError, match=r"^records\.jsonl: line 3: bad$") as error:
            futures[0].result()
        assert [f.result() for f in futures[1:]] == [1, 2]
    assert (error.value.line, error.value.reason) == (3, "bad")
