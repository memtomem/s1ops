"""A structured state's checks and hash stop at `STATE_MAX_VALUES` expanded values (#219)."""

from __future__ import annotations

import json
import time

import pytest

from s1ops.contracts import records
from s1ops.contracts.records import STATE_MAX_VALUES, canonical_state, inspect_json_state, state_sha256
from s1ops.monitor.backends import _SYSTEMONE_MAX_BYTES


def _doubling(depth: int) -> list:
    x: list = ["SECRET"]
    for _ in range(depth):
        x = [x, x]
    return x


def test_shared_references_that_expand_past_the_bound_are_refused_quickly() -> None:
    # 41 lists in memory, 2**40 leaves expanded: unbounded, this would never finish.
    state = _doubling(40)
    start = time.monotonic()
    with pytest.raises(ValueError, match=rf"limit of {STATE_MAX_VALUES} JSON values") as err:
        state_sha256(state)
    assert "SECRET" not in str(err.value)
    assert time.monotonic() - start < 120


def test_shared_references_under_the_bound_still_hash_as_their_tree() -> None:
    small = _doubling(4)
    tree = json.loads(json.dumps(small))  # the same values, no shared references
    assert canonical_state(small) == canonical_state(tree)
    assert state_sha256(small) == state_sha256(tree)


def test_the_bound_counts_per_occurrence_and_applies_without_max_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(records, "STATE_MAX_VALUES", 30)
    shared = [1, 2, 3]
    ok = [shared] * 7  # 1 + 7 * 4 = 29 values
    assert inspect_json_state(ok) == (2, 29)
    state_sha256(ok)
    with pytest.raises(ValueError, match="limit of 30 JSON values"):
        state_sha256([shared] * 8)  # 33 values
    with pytest.raises(ValueError, match="limit of 30 JSON values"):
        inspect_json_state([shared] * 8, max_values=None)


def test_a_larger_max_values_does_not_lift_the_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(records, "STATE_MAX_VALUES", 10)
    with pytest.raises(ValueError, match="limit of 10 JSON values"):
        canonical_state(list(range(20)), max_values=1000)
    with pytest.raises(ValueError, match="limit of 5 JSON values"):
        canonical_state(list(range(20)), max_values=5)


def test_a_string_state_has_no_value_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(records, "STATE_MAX_VALUES", 1)
    assert canonical_state("x" * 1000) == "x" * 1000


def test_every_state_within_the_system_one_byte_limit_is_under_the_bound() -> None:
    # Compact JSON spends at least 2n - 1 bytes on n values (each value at least one byte, and one
    # separator or bracket for every value but the root), so 32 MiB holds at most 2**24 of them.
    assert 2 * (STATE_MAX_VALUES + 1) - 1 > _SYSTEMONE_MAX_BYTES
    densest = [0] * 1000
    assert len(canonical_state(densest).encode()) == 2 * (len(densest) + 1) - 1
