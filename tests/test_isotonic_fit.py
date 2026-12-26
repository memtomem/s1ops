"""Isotonic fits and quadratic kappa, which scikit-learn computed until #327: the same bits, without it.

Values written as literals are scikit-learn 1.9.1's."""

from __future__ import annotations

import ast
import subprocess
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import scipy.optimize

import s1ops
from s1ops.contracts.records import Group
from s1ops.eval.judge import MAX_GRADE, _quadratic_kappa, agreement
from s1ops.improve.calibrate import FitError, _isotonic, fit_group

SRC = Path(s1ops.__file__).parent


def _fit(p, y) -> tuple[list[float], list[float]]:
    x, fitted = _isotonic(np.asarray(p), np.asarray(y))
    return x.tolist(), fitted.tolist()


def _group(p: np.ndarray, y: list[int]) -> Group:
    return Group(key=("q", "m", "noul"), classes=(False, True), P=np.column_stack([1 - p, p]), y=np.array(y),
                 items=tuple(("d", str(i)) for i in range(len(y))), splits=("val",) * len(y))


@pytest.mark.parametrize("p, y, expected", [
    ([0.1, 0.4, 0.9], [0, 0, 1], ([0.1, 0.4, 0.9], [0.0, 0.0, 1.0])),
    ([0.9, 0.2, 0.4], [1, 1, 0], ([0.2, 0.4, 0.9], [0.5, 0.5, 1.0])),  # a violation is pooled
    ([0.3, 0.3, 0.3, 0.8], [0, 1, 0, 0], ([0.3, 0.8], [0.25, 0.25])),  # by the number of records, not of values
    ([0.1, 0.2, 0.3, 0.4, 0.5], [0, 0, 0, 0, 1], ([0.1, 0.4, 0.5], [0.0, 0.0, 1.0])),  # inside a flat run
    ([0.3, 0.3], [0, 1], ([0.3], [0.5])),
    ([0.0, 0.75e-15, 1.5e-15], [0, 1, 0], ([0.0, 1.5e-15], [1 / 3, 1 / 3])),  # from the group's first value
    ([0.0, 1e-15], [0, 1], ([0.0, 1e-15], [0.0, 1.0])),
    ([0.0, np.nextafter(1e-15, 0.0)], [0, 1], ([0.0], [0.5])),
])
def test_an_isotonic_fit_by_hand(p, y, expected) -> None:
    assert _fit(p, y) == (pytest.approx(expected[0], abs=0), pytest.approx(expected[1], abs=1e-15))


def _reference(p, y) -> dict[float, Fraction]:
    """Pool adjacent violators in exact arithmetic: each distinct value's fitted mean."""
    blocks: list[list] = []
    for value in sorted(set(p)):
        labels = [int(b) for a, b in zip(p, y) if a == value]
        blocks.append([[value], sum(labels), len(labels)])
        while len(blocks) > 1 and Fraction(blocks[-2][1], blocks[-2][2]) >= Fraction(blocks[-1][1], blocks[-1][2]):
            values, total, count = blocks.pop()
            blocks[-1] = [blocks[-1][0] + values, blocks[-1][1] + total, blocks[-1][2] + count]
    return {v: Fraction(total, count) for values, total, count in blocks for v in values}


def test_an_isotonic_fit_is_the_exact_one_at_every_value() -> None:
    rng = np.random.default_rng(327)
    for _ in range(150):
        n = int(rng.integers(2, 80))
        p = np.round(rng.random(n), int(rng.integers(1, 5)))
        y = (rng.random(n) < p).astype(int)
        x, fitted = _fit(p, y)
        assert x == sorted(set(x)) and x[0] == p.min() and x[-1] == p.max()
        exact = _reference(p.tolist(), y)
        assert np.interp(sorted(exact), x, fitted) == pytest.approx([float(exact[v]) for v in sorted(exact)], abs=1e-12)


def test_a_solver_that_oversteps_is_clipped(monkeypatch) -> None:
    class Result:
        x = np.array([-1e-17, 1 + 1e-15])

    monkeypatch.setattr(scipy.optimize, "isotonic_regression", lambda y, weights: Result)
    assert _fit([0.1, 0.9], [0, 1]) == ([0.1, 0.9], [0.0, 1.0])


@pytest.mark.parametrize("p, y", [([0.0, -0.0, 0.5], [1, 0, 1]), ([-0.0, 0.0, 0.5], [0, 1, 1])])
def test_signed_zeros_give_one_fingerprint_in_either_order(p, y) -> None:
    fit = fit_group(_group(np.array(p), y), "isotonic", "val")
    assert str(fit.params["x"]) == "[-0.0, 0.5]"  # sorted by label within a value, so the false one is first
    assert fit.fit_sha256 == fit_group(_group(np.array([-0.0, 0.0, 0.5]), [0, 1, 1]), "isotonic", "val").fit_sha256


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_group_with_a_value_that_is_no_number_is_refused(bad) -> None:
    with pytest.raises(FitError, match="finite"):
        fit_group(_group(np.array([0.5, bad]), [0, 1]), "isotonic", "val")


def test_a_float32_group_is_fitted_in_float64() -> None:
    """scikit-learn fitted one in float32 and merged these two."""
    assert fit_group(_group(np.array([0.5, 0.5000001], np.float32), [0, 1]), "isotonic", "val").params["y"] == [0.0, 1.0]
    assert fit_group(_group(np.array([0.5] * 3, np.float32), [0, 0, 1]), "isotonic", "val").params == {"x": [0.5], "y": [1 / 3]}


@pytest.mark.parametrize("a, b, levels, kappa", [
    ([0, 0, 1], [0, 1, 1], 3, 0.3999999999999999),
    ([0, 1, 2], [1, 1, 2], 3, 0.6666666666666666),  # 0.6666666666666667 with the graders' totals swapped
    ([0, 1, 1000], [0, 1000, 1000], 1001, 0.4007203358364676),
    ([0] * 50_000, [1] * 50_000, 2, 0.0),  # their product is past int32
    ([False, True], [0, 1], 2, 1.0),
    ([True], [False], 2, 0.0),
    ([0, 1], [1, 0], 2, -1.0),
    ([0, 1.0, 1], [0, 1, 1], 3, 1.0),
])
def test_kappa_to_the_last_bit(a, b, levels, kappa) -> None:
    assert agreement(a, b, levels).weighted_kappa == kappa


@pytest.mark.parametrize("levels", [np.int8(12), np.int16(256), np.uint64(3)])
def test_levels_may_be_a_numpy_integer(levels) -> None:
    assert agreement([0, 0, 1], [0, 1, 1], levels).weighted_kappa == 0.3999999999999999


def test_the_bar_is_compared_with_that_bit() -> None:
    assert agreement([0, 0, 1], [0, 1, 1], 3, min_kappa=0.4).passes_bar is False


def test_a_fractional_grade_is_refused_and_an_undefined_kappa_is_nan() -> None:
    for grade in (0.5, Decimal(1), Fraction(1)):
        with pytest.raises(ValueError, match="whole numbers"):
            agreement([0, grade, 1], [0, 1, 1], 3)
    for grade in (0, MAX_GRADE):
        result = agreement([grade] * 4, [grade] * 4, MAX_GRADE + 1)
        assert result.weighted_kappa != result.weighted_kappa and result.as_dict()["weighted_kappa"] is None


def test_kappa_is_its_definition() -> None:
    rng = np.random.default_rng(1)
    for _ in range(100):
        k, n = int(rng.integers(2, 9)), int(rng.integers(2, 60))
        a = rng.integers(0, k, n).tolist()
        b = [min(k - 1, x + int(rng.integers(0, 2))) for x in a] if rng.random() < 0.5 else rng.integers(0, k, n).tolist()
        chance = sum(Fraction((x - y) ** 2, n * n) for x in a for y in b)
        if chance:
            exact = 1 - sum(Fraction((x - y) ** 2, n) for x, y in zip(a, b)) / chance
            assert _quadratic_kappa(a, b, k) == pytest.approx(float(exact), abs=1e-12)


def test_the_package_neither_imports_nor_needs_scikit_learn() -> None:
    files = [f for package in ("s1ops", "s1") for f in (SRC.parent / package).rglob("*.py")]
    named = {name.split(".")[0] for f in files for node in ast.walk(ast.parse(f.read_text(encoding="utf-8")))
             for name in ([a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])}
    assert "scipy" in named and "sklearn" not in named
    code = ("import sys; sys.modules['sklearn'] = None\nimport numpy as np\n"
            "from s1ops.improve.calibrate import _fit_params\nfrom s1ops.eval.judge import agreement\n"
            "P = np.array([[.8, .2], [.3, .7]])\n"
            "print(_fit_params('isotonic', 'noul', P, np.array([0, 1]))[0], agreement([0, 1], [0, 1], 2).weighted_kappa)")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={"PYTHONPATH": str(SRC.parent)})
    assert done.stdout.strip() == "{'x': [0.2, 0.7], 'y': [0.0, 1.0]} 1.0", done.stderr
