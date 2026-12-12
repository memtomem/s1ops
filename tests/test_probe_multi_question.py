"""Per-question `labels` and optional `questions` filter on states rows in `s1 probe` / `run_batch` (#77)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from s1ops.cli import main as cli_main
from s1ops.contracts.questions import question_id
from s1ops.contracts.records import read_records
from s1ops.demo import generate_workspace
from s1ops.ledger.journal import Ledger, lock_path
from s1ops.lint.loader import parse_question
from s1ops.monitor.runner import (
    BackendError,
    DeterministicMockBackend,
    check_labels,
    run_batch,
)

IMDB = {"type": "noul", "instructions": "Is the movie review positive?"}
YELP_REC = {"type": "noul", "instructions": "Does the reviewer recommend the place?"}
AGNEWS = {
    "type": "choice",
    "instructions": "Which topic?",
    "criteria": {"world": "World", "sports": "Sports", "business": "Business", "tech": "Sci/Tech"},
}
YELP_RATING = {
    "type": "score",
    "instructions": "Star rating?",
    "criteria": ["1 star", "2 stars", "3 stars", "4 stars", "5 stars"],
}
MIXED_QUESTIONS = {
    "imdb_positive": IMDB,
    "yelp_recommend": YELP_REC,
    "agnews_topic": AGNEWS,
    "yelp_rating": YELP_RATING,
}
QIDS = {name: question_id(parse_question(name, raw, frozenset()).question) for name, raw in MIXED_QUESTIONS.items()}


class CountingBackend:
    """Offline mock wrapper that records `(item_state, qid)` calls and optionally fails."""

    accepts_json_state = True

    def __init__(self, *, error: BackendError | None = None) -> None:
        self._mock = DeterministicMockBackend()
        self.error = error
        self.calls: list[tuple[object, str]] = []

    def infer(self, state, question, *, model_requested):
        self.calls.append((state, question_id(question)))
        if self.error is not None:
            raise self.error
        return self._mock.infer(state, question, model_requested=model_requested)


def _run(tmp_path: Path, states: list[dict], questions: dict | None = None, *, backend=None, **options):
    journal = tmp_path / "journal.jsonl"
    be = backend or CountingBackend()
    with Ledger(journal, cap_usd=1.0) as ledger:
        records = run_batch(
            states,
            MIXED_QUESTIONS if questions is None else questions,
            backend=be,
            ledger=ledger,
            model_requested="m",
            **options,
        )
    return records, be


def _probe_cli(tmp_path: Path, questions: dict, states_text: str, *extra: str):
    q_path = tmp_path / "questions.json"
    s_path = tmp_path / "states.jsonl"
    out = tmp_path / "out.jsonl"
    ledger = tmp_path / "ledger.jsonl"
    q_path.write_text(json.dumps(questions), encoding="utf-8")
    s_path.write_text(states_text, encoding="utf-8")
    out.write_bytes(b"stale\n")
    argv = ["probe", str(q_path), "--states", str(s_path), "-o", str(out), "--ledger", str(ledger), "--no-expand-probes", *extra]
    return argv, s_path, out, ledger


def _nothing_opened(out: Path, ledger: Path) -> bool:
    return out.read_bytes() == b"stale\n" and not ledger.exists() and not lock_path(ledger).exists()


def test_mixed_multi_question_dataset_in_one_probe_run(tmp_path: Path) -> None:
    """One `s1 probe` run handles mixed primitives, shared items across two questions, structured states, and per-row subsets."""
    states = [
        {
            "dataset": "imdb",
            "item_id": "imdb-1",
            "state": "great film",
            "questions": ["imdb_positive"],
            "labels": {"imdb_positive": True},
        },
        {
            "dataset": "yelp",
            "item_id": "yelp-1",
            "state": {"text": "solid ramen, quick service", "stars_hint": 4},
            "questions": ["yelp_recommend", "yelp_rating"],
            "labels": {"yelp_recommend": True, "yelp_rating": 4},
        },
        {
            "dataset": "agnews",
            "item_id": "ag-1",
            "state": "team wins finals",
            "questions": ["agnews_topic"],
            "labels": {"agnews_topic": "sports"},
        },
    ]
    lines = "\n".join(json.dumps(r) for r in states) + "\n"
    argv, _, out, _ = _probe_cli(tmp_path, MIXED_QUESTIONS, lines)
    assert cli_main(argv) == 0

    recs = read_records(out)
    assert [(r.dataset, r.item_id, r.question_id, r.primitive, r.label) for r in recs] == [
        ("imdb", "imdb-1", QIDS["imdb_positive"], "noul", True),
        ("yelp", "yelp-1", QIDS["yelp_recommend"], "noul", True),
        ("yelp", "yelp-1", QIDS["yelp_rating"], "score", 4),
        ("agnews", "ag-1", QIDS["agnews_topic"], "choice", "sports"),
    ]


def test_label_shorthand_composes_with_questions_filter(tmp_path: Path) -> None:
    """Single `label` shorthand is checked only against the row's selected questions."""
    states = [
        {"item_id": "i1", "state": "s1", "questions": ["imdb_positive"], "label": False},
        {"item_id": "i2", "state": "s2", "questions": ["agnews_topic"], "label": "world"},
        {"item_id": "i3", "state": "s3", "questions": ["yelp_rating"], "label": 2},
    ]
    records, be = _run(tmp_path, states)
    assert len(be.calls) == 3
    assert [(r["item_id"], r["question_id"], r["label"]) for r in records] == [
        ("i1", QIDS["imdb_positive"], False),
        ("i2", QIDS["agnews_topic"], "world"),
        ("i3", QIDS["yelp_rating"], 2),
    ]


def test_labels_without_questions_probes_all_and_omits_missing_keys(tmp_path: Path) -> None:
    """Without `questions`, every question is probed; unlabeled ones omit `label`, explicit `null` keeps it."""
    states = [
        {"item_id": "i1", "state": "s1", "labels": {"imdb_positive": True, "agnews_topic": None}},
        {"item_id": "i2", "state": "s2", "labels": {}},
    ]
    records, be = _run(tmp_path, states, questions={"imdb_positive": IMDB, "agnews_topic": AGNEWS, "yelp_rating": YELP_RATING})
    assert len(be.calls) == 6
    by_item_q = {(r["item_id"], r["question_id"]): ("label" in r, r.get("label")) for r in records}
    assert by_item_q == {
        ("i1", QIDS["imdb_positive"]): (True, True),
        ("i1", QIDS["agnews_topic"]): (True, None),
        ("i1", QIDS["yelp_rating"]): (False, None),
        ("i2", QIDS["imdb_positive"]): (False, None),
        ("i2", QIDS["agnews_topic"]): (False, None),
        ("i2", QIDS["yelp_rating"]): (False, None),
    }


def test_questions_order_follows_questions_file_and_expands_probes(tmp_path: Path) -> None:
    """`questions` keeps `work_questions` order, expands noul probes when `probe_mode=True`, and labels `noul` only."""
    states = [
        {
            "item_id": "i1",
            "state": "s1",
            "questions": ["yelp_rating", "imdb_positive"],
            "labels": {"imdb_positive": True, "yelp_rating": 3},
        },
    ]
    records, be = _run(tmp_path, states, probe_mode=True)
    assert len(be.calls) == 4
    summary = [(r.get("probe_question"), r.get("probe_role"), r["primitive"], "label" in r, r.get("label")) for r in records]
    assert summary == [
        ("imdb_positive", "noul", "noul", True, True),
        ("imdb_positive", "twin", "choice", False, None),
        ("imdb_positive", "inverse", "noul", False, None),
        (None, None, "score", True, 3),
    ]


def test_failed_requests_keep_per_question_label_on_labeled_roles_only(tmp_path: Path) -> None:
    states = [{"item_id": "i1", "state": "s1", "questions": ["imdb_positive", "agnews_topic"], "labels": {"imdb_positive": False, "agnews_topic": "tech"}}]
    records, _ = _run(tmp_path, states, backend=CountingBackend(error=BackendError("timeout", sent=None)), probe_mode=True)
    summary = [(r.get("probe_role"), r["primitive"], r["error_code"], "label" in r, r.get("label")) for r in records]
    assert summary == [
        ("noul", "noul", "timeout", True, False),
        ("twin", "choice", "timeout", False, None),
        ("inverse", "noul", "timeout", False, None),
        (None, "choice", "timeout", True, "tech"),
    ]


def test_null_labels_and_null_questions_are_treated_as_absent(tmp_path: Path) -> None:
    states = [
        {"item_id": "i1", "state": "s1", "labels": None, "questions": None},
        {"item_id": "i2", "state": "s2", "label": True, "questions": None},
    ]
    records, be = _run(tmp_path, states, questions={"imdb_positive": IMDB})
    assert len(be.calls) == 2
    assert ("label" in records[0], records[1]["label"]) == (False, True)


@pytest.mark.parametrize(
    "row, expected",
    [
        pytest.param(
            {"item_id": "i", "state": "s", "label": True, "labels": {"imdb_positive": True}},
            "row 1: carry 'label' or 'labels', not both",
            id="both-non-null",
        ),
        pytest.param(
            {"item_id": "i", "state": "s", "label": True, "labels": None},
            "row 1: carry 'label' or 'labels', not both",
            id="label-and-null-labels",
        ),
        pytest.param(
            {"item_id": "i", "state": "s", "label": None, "labels": {"imdb_positive": True}},
            "row 1: carry 'label' or 'labels', not both",
            id="null-label-and-labels",
        ),
        pytest.param(
            {"item_id": "i", "state": "s", "label": None, "labels": None},
            "row 1: carry 'label' or 'labels', not both",
            id="both-null",
        ),
        pytest.param(
            {"item_id": "i", "state": "s", "labels": ["true"]},
            "row 1: 'labels' must be an object, got list",
            id="labels-not-mapping",
        ),
        pytest.param(
            {"item_id": "i", "state": "s", "labels": {1: True}},
            "row 1: 'labels' keys must be strings, got int",
            id="labels-non-str-key",
        ),
        pytest.param(
            {"item_id": "i", "state": "s", "labels": {"no_such": True}},
            "row 1: unknown question 'no_such' in 'labels'",
            id="labels-unknown-question",
        ),
        pytest.param(
            {"item_id": "i", "state": "s", "labels": {"q" * 50: True}},
            "row 1: unknown question " + repr("q" * 40) + "... (50 characters) in 'labels'",
            id="labels-unknown-long-truncated",
        ),
        pytest.param(
            {"item_id": "i", "state": "s", "questions": ["imdb_positive"], "labels": {"imdb_positive": True, "agnews_topic": "world"}},
            "row 1: 'labels' names 'agnews_topic', which 'questions' leaves out",
            id="labels-outside-questions",
        ),
        pytest.param(
            {"item_id": "i", "state": "s", "labels": {"agnews_topic": "nope"}},
            "row 1: question 'agnews_topic': choice label 'nope' is not one of the options ['world', 'sports', 'business', 'tech']",
            id="labels-bad-choice",
        ),
        pytest.param(
            {"item_id": "i", "state": "s", "labels": {"yelp_rating": True}},
            "row 1: question 'yelp_rating': score label must be an integer level, got True",
            id="labels-bad-score-bool",
        ),
        pytest.param(
            {"item_id": "i", "state": "s", "questions": "imdb_positive"},
            "row 1: 'questions' must be a list of question names, got str",
            id="questions-str",
        ),
        pytest.param(
            {"item_id": "i", "state": "s", "questions": {"imdb_positive": True}},
            "row 1: 'questions' must be a list of question names, got dict",
            id="questions-dict",
        ),
        pytest.param(
            {"item_id": "i", "state": "s", "questions": 7},
            "row 1: 'questions' must be a list of question names, got int",
            id="questions-int",
        ),
        pytest.param(
            {"item_id": "i", "state": "s", "questions": []},
            "row 1: 'questions' must not be empty",
            id="questions-empty",
        ),
        pytest.param(
            {"item_id": "i", "state": "s", "questions": [1]},
            "row 1: 'questions' entries must be strings, got int",
            id="questions-non-str-entry",
        ),
        pytest.param(
            {"item_id": "i", "state": "s", "questions": ["imdb_positive", "imdb_positive"]},
            "row 1: duplicate question 'imdb_positive' in 'questions'",
            id="questions-duplicate",
        ),
        pytest.param(
            {"item_id": "i", "state": "s", "questions": ["typo"]},
            "row 1: unknown question 'typo' in 'questions'",
            id="questions-unknown",
        ),
        pytest.param(
            {"item_id": "i", "state": "s", "questions": ["x" * 50]},
            "row 1: unknown question " + repr("x" * 40) + "... (50 characters) in 'questions'",
            id="questions-unknown-long-truncated",
        ),
        pytest.param(
            {"item_id": "i", "state": "s", "questions": ["imdb_positive", "agnews_topic"], "label": True},
            "row 1: question 'agnews_topic': choice label must be a string, got True",
            id="label-shorthand-mismatch-among-selected",
        ),
    ],
)
def test_bad_labels_or_questions_refused_before_any_call(tmp_path: Path, row: dict, expected: str) -> None:
    be = CountingBackend()
    with pytest.raises(ValueError) as caught:
        _run(tmp_path, [row], backend=be)
    assert str(caught.value) == expected
    assert be.calls == []
    assert not (tmp_path / "journal.jsonl").exists()


def test_direct_check_labels_handles_empty_questions_map() -> None:
    with pytest.raises(ValueError, match=r"^row 1: unknown question 'q' in 'questions'$"):
        check_labels([{"item_id": "i", "state": "s", "questions": ["q"]}], [])
    with pytest.raises(ValueError, match=r"^row 1: unknown question 'q' in 'labels'$"):
        check_labels([{"item_id": "i", "state": "s", "labels": {"q": True}}], [])


def test_cli_refuses_bad_labels_or_questions_before_opening_anything(tmp_path: Path, capsys) -> None:
    row = {"item_id": "i", "state": "SECRET_TEXT", "questions": ["imdb_positive"], "labels": {"agnews_topic": "world"}}
    argv, s_path, out, ledger = _probe_cli(tmp_path, MIXED_QUESTIONS, json.dumps(row) + "\n")
    assert cli_main(argv) == 1
    err = capsys.readouterr().err
    assert err == f"s1: {s_path}: row 1: 'labels' names 'agnews_topic', which 'questions' leaves out\n"
    assert "SECRET_TEXT" not in err
    assert _nothing_opened(out, ledger)


@pytest.mark.parametrize(
    "text, suffix",
    [
        pytest.param(
            '{"item_id": "i1", "state": "SECRET", "labels": {"imdb_positive": true, "imdb_positive": false}}\n',
            "line 1: duplicate object key",
            id="jsonl-repeated-in-labels",
        ),
        pytest.param(
            '{"item_id": "i1", "state": "SECRET", "label": true}\n{"item_id": "i2", "state": "SECRET", "item_id": "i3"}\n',
            "line 2: duplicate object key",
            id="jsonl-repeated-top-level",
        ),
        pytest.param(
            '[{"item_id": "i1", "state": "SECRET", "labels": {"imdb_positive": true, "imdb_positive": false}}]\n',
            "duplicate object key",
            id="json-array-repeated-in-labels",
        ),
    ],
)
def test_cli_probe_refuses_repeated_json_keys_in_labels_without_quoting_keys(
    tmp_path: Path, capsys, text: str, suffix: str
) -> None:
    argv, s_path, out, ledger = _probe_cli(tmp_path, MIXED_QUESTIONS, text)
    assert cli_main(argv) == 1
    err = capsys.readouterr().err
    assert err == f"s1: {s_path}: {suffix}\n"
    assert "SECRET" not in err and "imdb_positive" not in err
    assert _nothing_opened(out, ledger)


def test_labelaudit_sheet_accepts_states_with_labels_and_questions(tmp_path: Path) -> None:
    ws = generate_workspace(tmp_path / "ws")
    rows = [json.loads(line) for line in Path(ws["states_local"]).read_text(encoding="utf-8").splitlines() if line.strip()]
    enriched = tmp_path / "states_multi.jsonl"
    enriched.write_text(
        "".join(
            json.dumps({**r, "questions": ["q_main"], "labels": {"q_main": True}}) + "\n"
            for r in rows
        ),
        encoding="utf-8",
    )
    sheet_base, key_base = tmp_path / "sheet_base.md", tmp_path / "key_base.json"
    sheet_multi, key_multi = tmp_path / "sheet_multi.md", tmp_path / "key_multi.json"
    for states_path, sheet, key in (
        (ws["states_local"], sheet_base, key_base),
        (str(enriched), sheet_multi, key_multi),
    ):
        rc = cli_main(
            [
                "labelaudit", "sheet", ws["records"],
                "--states", states_path,
                "--fit", ws["fits"],
                "-o", str(sheet),
                "-k", str(key),
                "--top", "3",
                "--controls", "2",
                "--seed", "42",
            ]
        )
        assert rc == 0
    assert sheet_multi.read_bytes() == sheet_base.read_bytes()
    assert key_multi.read_bytes() == key_base.read_bytes()
