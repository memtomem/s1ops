"""Check navigation and examples in the source checkout."""
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

import pytest


ROOT = Path(__file__).resolve().parents[1]
PUBLIC_ROOT = "https://github.com/memtomem/s1ops/blob/main/"


def test_guides_with_executable_examples_are_present():
    for name in ("CLI", "TRAINING"):
        assert (ROOT / "docs" / f"{name}.md").is_file()


def test_documentation_navigation():
    if not (ROOT / ".git").exists():
        pytest.skip("Full documentation is only available in the repository")
    docs = ROOT / "docs"
    pages = [ROOT / "README.md", ROOT / "CONTRIBUTING.md", ROOT / "SECURITY.md", ROOT / "CHANGELOG.md", *docs.glob("*.md")]
    index = (docs / "README.md").read_text(encoding="utf-8")
    for page in docs.glob("*.md"):
        if page.name != "README.md":
            assert re.search(r"\]\(" + re.escape(page.name) + r"(?:#|\))", index), f"Unlisted guide: {page.name}"
    for page in pages:
        source = page.read_text(encoding="utf-8")
        assert len(re.findall(r"^```", source, re.M)) % 2 == 0, page
        prose = re.sub(r"^```.*?^```", "", source, flags=re.M | re.S)
        for link in re.findall(r"\]\(([^)\s]+)\)", prose):
            if page == ROOT / "README.md":
                # A public link to loopback sends readers to their own computer.
                assert urlsplit(link).hostname not in {"localhost", "127.0.0.1", "::1"}, link
            if link.startswith(PUBLIC_ROOT):
                link = link[len(PUBLIC_ROOT):]
                base = ROOT
            elif ":" in link:
                continue
            else:
                base = page.parent
            name, _, fragment = unquote(link).partition("#")
            target = (base / name).resolve() if name else page
            assert target.is_relative_to(ROOT) and target.is_file(), (page, link)
            if fragment and target.suffix == ".md":
                headings = re.findall(r"^#{1,6} +(.+)$", target.read_text(encoding="utf-8"), re.M)
                anchors = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}
                assert fragment in anchors, (page, link)


def test_the_readme_example_gives_the_numbers_the_guides_state(tmp_path, monkeypatch):
    """The first-analysis snippet is copied into the Workbench page, and README.md and
    docs/WORKBENCH.md quote its counts: run it and hold the three together."""
    import json
    import subprocess
    import sys

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    snippet = readme.split("python - <<'PY'\n", 1)[1].split("PY\n```", 1)[0]
    page = (ROOT / "web/page/js/table-kit.js").read_text(encoding="utf-8")
    assert json.dumps("python - <<'PY'\n" + snippet + "PY", ensure_ascii=False) in page

    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": ""}
    out = subprocess.run([sys.executable, "-c", snippet], cwd=tmp_path, env=env, capture_output=True, text=True, check=True)
    assert "inserted=300" in out.stdout
    rows = [json.loads(line) for line in (tmp_path / "s1-data/refunds/records.jsonl").read_text().splitlines()]
    correct = sum((row["p"] >= 0.5) == row["label"] for row in rows)
    assert (len(rows), correct) == (300, 226) and "**75.3%**" in readme

    guide = (ROOT / "docs/WORKBENCH.md").read_text(encoding="utf-8")
    for lo, hi in [(0.5, 0.5), (0.3, 0.7), (0.2, 0.8), (0.1, 0.9)]:
        automatic = [row for row in rows if not lo <= row["p"] < hi]
        wrong = sum((row["p"] >= hi) != row["label"] for row in automatic)
        assert f"| {lo:.2f} and {hi:.2f} | {len(automatic)} | {len(rows) - len(automatic)} | {wrong} |" in guide
    assert "from 74 to 13" in readme


def _guides():
    return [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]


def test_guides_run_the_published_image():
    """The image name of a local build pulls nothing, so a guide that uses it needs a checkout."""
    image = "ghcr.io/memtomem/s1ops-community"
    named = set()
    for page in _guides():
        if page.name in {"COMMUNITY_RELEASE.md", "NEXT_STEPS_PLAN.md"}:
            continue
        source = page.read_text(encoding="utf-8")
        for command in re.findall(r"docker run (?:[^\n`]*\\\n)*[^\n`]*", source):
            # The first word after `docker run` that is an image: the published name, or `"$image"` where the guide sets it.
            names = re.findall(r'(?<![\w/.-])(?:ghcr\.io/\S+|s1ops-community\S*|"\$image")', command)
            assert names and (names[0].startswith((image + ":", image + "@")) or names[0] == '"$image"'), (page.name, command)
            if names[0] == '"$image"':
                assert page.name == "SHARING.md" or f"\nimage={image}:" in source, page.name  # SHARING.md takes the bridge setup's
        for value in re.findall(r"^image=(\S+)", source, re.M):
            assert value.startswith(image + ":"), (page.name, value)
        named |= set(re.findall(re.escape(image) + r":([0-9.]+[0-9])", source))
    assert len(named) == 1, named


def test_the_korean_guide_states_the_same_refund_numbers():
    korean = (ROOT / "docs/GETTING_STARTED_KO.md").read_text(encoding="utf-8")
    english = (ROOT / "docs/WORKBENCH.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| (0\.\d\d) and (0\.\d\d) (\|.*\|)$", english, re.M)
    assert len(rows) == 4
    for lo, hi, counts in rows:
        assert re.search(rf"^\| {re.escape(lo)}과 {re.escape(hi)} {re.escape(counts)}$", korean, re.M), (lo, hi)
def test_guides_name_one_published_version():
    """A reader can only pull and install what is published. So the guides stay at the last published
    version until the new image is on GHCR (docs/COMMUNITY_RELEASE.md), and never run ahead."""
    from s1ops import __version__

    named = {}
    for page in [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]:
        if page.name in {"NEXT_STEPS_PLAN.md", "COMMUNITY_RELEASE.md"}:
            continue
        found = re.findall(r"s1ops-community:(\d+\.\d+\.\d+)|s1ops==(\d+\.\d+\.\d+)|/s1ops/(?:releases/tag/|blob/)?v(\d+\.\d+\.\d+)|`s1 (\d+\.\d+\.\d+)`", page.read_text(encoding="utf-8"))
        for version in (next(filter(None, groups)) for groups in found):
            named.setdefault(version, set()).add(page.name)
    assert len(named) == 1, named
    (guides,) = named
    workflow = (ROOT / ".github/workflows/container.yml").read_text(encoding="utf-8")
    image = re.search(r"^  VERSION: (\S+)$", workflow, re.M).group(1)
    assert workflow.count(f"s1ops-community-{image}-linux-") == 2  # the two checksums are this version's

    def order(version):
        return tuple(map(int, version.split(".")))

    assert order(guides) <= order(image) <= order(__version__), (guides, image, __version__)


def _blocks(name, language):
    source = (ROOT / "docs" / name).read_text(encoding="utf-8")
    return re.findall(rf"^```{language}\n(.*?)^```", source, re.M | re.S)


# The wheel has none of these, so an SDK example must run while they cannot be imported.
PIP_ONLY = "import sys\nfor name in ('s1ops.cli', 's1ops.demo', 's1ops.registry', 's1ops.web', 'fastapi', 'starlette', 'uvicorn', 'httpx', 'pytest'):\n    sys.modules[name] = None\n"


def _run(args, cwd):
    import subprocess
    import sys

    # A script file runs through runpy, under the same restriction as a snippet.
    code = args[1] if args[0] == "-c" else f"import runpy\nsys.argv = {args!r}\nrunpy.run_path({args[0]!r}, run_name='__main__')\n"
    args = ["-c", PIP_ONLY + code]
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": ""}
    return subprocess.run([sys.executable, *args], cwd=cwd, env=env, capture_output=True, text=True, check=True).stdout


@pytest.mark.parametrize("guide, answers", [("YOUR_DATA.md", "yes review no"), ("YOUR_DATA_KO.md", "예 검토 아니오")])
def test_the_data_guides_run_as_written(tmp_path, monkeypatch, guide, answers):
    import json
    import shlex

    from fastapi.testclient import TestClient

    from s1ops.cli import main
    from s1ops.web.app import create_app

    (tmp_path / "predictions.csv").write_text(_blocks(guide, "csv")[0], encoding="utf-8")
    command = next(b for b in _blocks(guide, "bash") if "from_csv.py predictions.csv" in b)
    python, script, *arguments = shlex.split(command.split("\n", 1)[1].replace("\\\n", ""))  # the first line downloads the script
    assert (python, script) == ("python", "from_csv.py")
    importer = [str(ROOT / "examples" / script), *arguments]
    assert "inserted=3" in _run(importer, tmp_path)
    (tmp_path / "predictions.csv").write_text(_blocks(guide, "csv")[0].replace("0.64,,", "0.64,yes,"), encoding="utf-8")
    assert "labels_filled=1" in _run(importer, tmp_path)

    log, tune, gate, drift, check = _blocks(guide, "python")
    (tmp_path / "calls.jsonl").write_text('{"request_id": "r-17", "answer": "no", "confidence": 0.92}\n', encoding="utf-8")
    assert "inserted=1" in _run(["-c", log], tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "s1-data/mine/records.jsonl").read_text(encoding="utf-8").splitlines()]
    assert next(row for row in rows if row["item_id"] == "r-17")["p"] == pytest.approx(0.08)

    # The log alone gives nothing to simulate until a row is run again with its answer.
    alone = tmp_path / "log-only"
    alone.mkdir()
    (alone / "calls.jsonl").write_text((tmp_path / "calls.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    _run(["-c", log], alone)
    only = TestClient(create_app(workspace_dir=alone / "s1-data/mine"))
    assert only.get("/api/simulate-policy").json() == {"group": None}
    labeled = log.replace('question_id=s1.question_id(question), primitive="noul",', 'question_id=s1.question_id(question), primitive="noul", label=False,')
    assert labeled != log and "labels_filled=1" in _run(["-c", labeled], alone)
    assert only.get("/api/simulate-policy").json()["display"]["tune_command"]

    # The policy is written by the command the simulator offers, under the name that command gives it.
    client = TestClient(create_app(workspace_dir=tmp_path / "s1-data/mine"))
    shown = client.get("/api/simulate-policy", params={"tau_low": 0.2, "tau_high": 0.8}).json()["display"]["tune_command"]
    words = shlex.split(shown)
    monkeypatch.chdir(words[1])
    assert words[:1] + words[2:4] == ["cd", "&&", "s1"] and main(words[4:]) == 0
    by_command = Path(words[1]) / words[words.index("-o") + 1]
    assert _run(["-c", gate.replace("policy.json", by_command.name)], tmp_path).strip() == answers

    # With pip alone: the guide's own lines write the policy the command wrote, and the gate reads it.
    from s1ops.contracts.schemas import load_policies

    said = _run(["-c", tune], tmp_path).split()
    (made,), (commanded,) = load_policies(tmp_path / "s1-data/mine/policy.json"), load_policies(by_command)
    assert made.policy_sha256 == commanded.policy_sha256 and (made.band_lo, made.band_hi) == (0.2, 0.8)
    assert made.metrics_on_split == commanded.metrics_on_split and made.source_sha256 == commanded.source_sha256
    assert [int(word) for word in said if word.isdigit()] in ([made.metrics_on_split["accepted"], made.n, made.metrics_on_split["errors"]], [made.n, made.metrics_on_split["accepted"], made.metrics_on_split["errors"]])
    assert _run(["-c", gate], tmp_path).strip() == answers

    # A month later: new identifiers in another folder, first without answers, then with them.
    later = [f"n-{i},{p},{{}}" for i, p in enumerate((0.95, 0.9, 0.5, 0.1, 0.85, 0.99, 0.98, 0.5))]
    arguments[arguments.index("s1-data/mine")] = "s1-data/next"
    importer = [str(ROOT / "examples" / script), *arguments]
    for truths, expected in ((("",) * 8, "inserted=8"), (("yes", "no", "yes", "no", "yes", "", "", ""), "labels_filled=5")):
        lines = ["id,p,label", *(row.format(truth) for row, truth in zip(later, truths))]
        (tmp_path / "predictions.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        assert expected in _run(importer, tmp_path)
        shown = _run(["-c", drift], tmp_path)
        # The guide's four records: 0.91, 0.08 and 0.08 are decided, 0.64 is not. Here the two at 0.5 are not.
        assert shown.startswith("OK ") and shown.rstrip().endswith("0.25 -> 0.25")
    counted, bound = _run(["-c", check], tmp_path).splitlines()
    # Accepted, of the five labeled (not of all eight), wrong; the Korean sentence starts with the five.
    assert [int(word) for word in counted.split() if word.isdigit()] == ([4, 5, 1] if guide == "YOUR_DATA.md" else [5, 4, 1])
    assert float(bound.split()[-1]) == pytest.approx(0.751395, abs=1e-6)  # Clopper-Pearson, 1 wrong of 4


def test_the_python_guide_shows_choice_and_score_questions(tmp_path):
    import json

    from s1ops.contracts.questions import ChoiceQuestion, ScoreQuestion, question_id
    from s1ops.contracts.records import read_records, select

    (example,) = [b for b in _blocks("PYTHON.md", "python") if "ChoiceQuestion(" in b]
    assert "inserted=2" in _run(["-c", example], tmp_path)
    groups = select(read_records(tmp_path / "s1-data/triage/records.jsonl")).groups
    assert {g.primitive: (g.classes, g.y.tolist()) for g in groups} == {"choice": (("billing", "technical", "other"), [0]), "score": ((0, 1, 2), [1])}
    rows = {row["primitive"]: row for row in map(json.loads, (tmp_path / "s1-data/triage/records.jsonl").read_text(encoding="utf-8").splitlines())}
    teams = {"billing": "Payments and refunds", "technical": "Errors and outages", "other": "Anything else"}
    topic = ChoiceQuestion(instructions="Which team should handle this ticket?", criteria=teams)
    urgency = ScoreQuestion(instructions="How urgent is this ticket?", criteria=["can wait", "this week", "today"])
    assert (rows["choice"]["question_id"], rows["score"]["question_id"]) == (question_id(topic), question_id(urgency))
    assert (rows["choice"]["choice"], rows["choice"]["confidence"], rows["choice"]["probabilities"]) == ("billing", 0.82, {"billing": 0.82, "technical": 0.13, "other": 0.05})
    assert (rows["score"]["score"], rows["score"]["confidence"], rows["score"]["probabilities"]) == (1.6, 0.7, {"0": 0.1, "1": 0.2, "2": 0.7})


def test_the_python_guide_checks_drift(tmp_path):
    import json

    (example,) = [b for b in _blocks("PYTHON.md", "python") if "audit_drift(" in b]
    write = next(b for b in _blocks("PYTHON.md", "python") if 'open("my_records.jsonl", "w"' in b)
    first, second = "q-0a75add9f6464fc5", "q-" + "f" * 16  # the guide's question, and one that stays as it was
    _run(["-c", write], tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "my_records.jsonl").read_text(encoding="utf-8").splitlines()]
    for name, moved in (("before", 0.0), ("after", 0.4)):
        (tmp_path / "s1-data" / name).mkdir(parents=True)
        # No label on either side, and more of the later calls to another model name: only the later
        # file's mismatches are counted, so swapped paths would say another number.
        lines = [
            json.dumps({**{k: v for k, v in row.items() if k != "label"}, "p": min(0.99, row["p"] + moved), "model_requested": "jev-latest" if moved and i < 7 else "jev-1.13.0"}) + "\n"
            for i, row in enumerate(rows)
        ]
        lines += [json.dumps({**{k: v for k, v in row.items() if k != "label"}, "question_id": second, "model_requested": "jev-1.13.0"}) + "\n" for row in rows]
        (tmp_path / "s1-data" / name / "records.jsonl").write_text("".join(lines), encoding="utf-8")
    shown, unmoved = _run(["-c", example], tmp_path).splitlines()
    assert shown.startswith(f"{first} CRITICAL [") and unmoved == f"{second} OK []"
    assert " CRITICAL ['7/200 current records have model_requested != model_served'" in shown
    assert "severe probability distribution shift: PSI=" in shown


def test_the_python_guide_calibrates_with_pip_alone(tmp_path):
    write, fit, tune = [b for b in _blocks("PYTHON.md", "python") if "my_records.jsonl" in b]
    _run(["-c", write], tmp_path)
    shown = _run(["-c", fit], tmp_path).splitlines()
    assert shown == ["0.188 -> 0.06", "0.143"]
    assert "# -> " + shown[0] in fit and f"could produce: {shown[1]}" in fit
    assert (tmp_path / "fits.json").is_file()

    # ... and tunes a policy and routes with it.
    shown = _run(["-c", tune], tmp_path).splitlines()
    assert shown == ["0.562 89 of 100 4", "0.97 ALLOW", "0.55 ESCALATE", "0.02 BLOCK"]
    assert "# -> " + shown[0] in tune and "# -> 0.97 ALLOW, then 0.55 ESCALATE, then 0.02 BLOCK" in tune
    assert (tmp_path / "policy.json").is_file()


def test_the_reference_lists_every_exported_exception():
    """An inventory: each exported name once, with its base class. It does not check who raises it."""
    import sqlite3

    import s1ops

    section = (ROOT / "docs/REFERENCE.md").read_text(encoding="utf-8").split("### Exceptions\n", 1)[1]
    exported = {n: getattr(s1ops, n) for n in s1ops.__all__ if isinstance(getattr(s1ops, n), type) and issubclass(getattr(s1ops, n), Exception)}
    listed = {}
    for names, base in re.findall(r"^\| (`[^|]*) \| `([\w.]+)` \|", section, re.M):
        listed.update({name: base for name in re.findall(r"`(\w+)`", names)})
    assert set(listed) == set(exported)
    assert all(issubclass(exported[name], {"ValueError": ValueError, "RuntimeError": RuntimeError, "sqlite3.OperationalError": sqlite3.OperationalError}[base]) for name, base in listed.items())
