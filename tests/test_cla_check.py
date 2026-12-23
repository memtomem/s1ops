"""The CLA check against a fake GitHub API: who has to sign, what a comment records, what status is set."""
from __future__ import annotations

import base64
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TEXT = "I have read the CLA Document and I hereby sign the CLA"
SHA = "a" * 40


@pytest.fixture
def cla(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("cla_check", ROOT / ".github" / "cla-check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Hub:
        store: list | None = None  # None: the signatures file does not exist yet
        commits: list = [{"sha": SHA, "author": {"login": "outsider", "id": 5}}]
        total: int | None = None
        statuses: list = []
        comments: list = []
        broken = False

        def api(self, endpoint, *, method="GET", token=None, payload=None):
            if "/contents/" in endpoint:
                if method == "PUT":
                    self.store = json.loads(base64.b64decode(payload["content"]))["signedContributors"]
                    return {}
                if self.broken:
                    raise module.GitHubApiError(["gh"], "HTTP 500")
                if self.store is None:
                    raise module.GitHubApiError(["gh"], "HTTP 404: Not Found")
                return {"sha": "1", "content": base64.b64encode(json.dumps({"signedContributors": self.store}).encode()).decode()}
            if "/compare/" in endpoint:
                return {"commits": self.commits if endpoint.endswith("page=1") else [], "total_commits": self.total or len(self.commits)}
            if "/statuses/" in endpoint:
                self.statuses.append(payload)
                return {}
            if "/pulls/" in endpoint:
                return PULL
            if endpoint.endswith("/comments") and method == "POST":
                self.comments.append(payload["body"])
                return {}
            return []

        def run(self, event: dict) -> int:
            path = tmp_path / "event.json"
            path.write_text(json.dumps({"repository": {"id": 1}, **event}))
            monkeypatch.setenv("GITHUB_EVENT_PATH", str(path))
            return module.main()

    PULL = {"number": 7, "user": {"login": "outsider", "id": 5}, "base": {"sha": "b" * 40}, "head": {"sha": SHA}}
    hub = Hub()
    hub.statuses, hub.comments = [], []
    hub.pull = {"pull_request": PULL}
    for name, value in {"GITHUB_REPOSITORY": "memtomem/s1ops", "GITHUB_TOKEN": "t", "CLA_ALLOWLIST": "1,2"}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(module, "gh_api", hub.api)
    return hub


def _comment(body: str, login: str = "outsider", user_id: int = 5) -> dict:
    return {"issue": {"number": 7, "pull_request": {"url": "x"}}, "comment": {"id": 3, "created_at": "2026-12-23T00:00:00Z", "body": body, "user": {"login": login, "id": user_id}}}


def test_an_unsigned_contributor_is_asked_and_signing_settles_it(cla) -> None:
    assert cla.run(cla.pull) == 0
    assert cla.statuses[-1]["state"] != "success" and "outsider" in cla.statuses[-1]["description"]
    assert TEXT in cla.comments[-1] and "memtomem/s1ops/blob/main/CLA.md" in cla.comments[-1]
    # The first signature is written to a store that does not exist yet.
    assert cla.run(_comment(TEXT + "\n")) == 0
    assert [s["name"] for s in cla.store] == ["outsider"] and cla.statuses[-1]["state"] == "success"
    assert cla.statuses[-1]["context"] == "CLA / PR #7"


@pytest.mark.parametrize("body", ["> " + TEXT, "Do I write: " + TEXT + "?", "thanks"])
def test_only_the_sentence_itself_signs(cla, body) -> None:
    assert cla.run(_comment(body)) == 0
    assert cla.store is None and cla.statuses == []


def test_someone_else_cannot_sign_for_the_author(cla) -> None:
    cla.run(_comment(TEXT, login="friend", user_id=6))
    assert [s["name"] for s in cla.store] == ["friend"] and cla.statuses[-1]["state"] != "success"


def test_maintainers_and_bots_need_no_signature(cla) -> None:
    cla.commits = [{"sha": SHA, "author": {"login": "memtomem", "id": 1}}]
    cla.pull["pull_request"]["user"] = {"login": "dependabot[bot]", "id": 2}
    cla.run(cla.pull)
    assert cla.statuses[-1]["state"] == "success"
    cla.commits = [{"sha": SHA, "author": {"login": "memtomem", "id": 77}}]  # another account under that name
    cla.run(cla.pull)
    assert cla.statuses[-1]["state"] != "success"


def test_a_commit_of_no_github_account_is_not_passed_over(cla) -> None:
    cla.store = [{"name": "outsider", "id": 5}]
    cla.commits = [{"sha": SHA, "author": None}]
    cla.run(cla.pull)
    assert cla.statuses[-1]["state"] != "success" and "aaaaaaa" in cla.statuses[-1]["description"]


def test_a_signature_belongs_to_the_account_not_the_name(cla) -> None:
    cla.store = [{"name": "old-name", "id": 5}]  # signed, then renamed to `outsider`
    cla.run(cla.pull)
    assert cla.statuses[-1]["state"] == "success"
    cla.store = [{"name": "outsider", "id": 99}]  # someone else signed under that name before
    cla.run(cla.pull)
    assert cla.statuses[-1]["state"] != "success"


def test_an_incomplete_comparison_is_an_error(cla) -> None:
    cla.store, cla.total = [{"name": "outsider", "id": 5}], 3
    with pytest.raises(RuntimeError, match="1 of 3"):
        cla.run(cla.pull)
    assert cla.statuses[-1]["state"] == "error"


def test_a_failed_evaluation_leaves_no_earlier_result_standing(cla) -> None:
    cla.broken = True
    with pytest.raises(Exception, match="500"):
        cla.run(cla.pull)
    assert cla.statuses[-1]["state"] == "error"


def test_the_workflow_never_checks_out_the_pull_request() -> None:
    source = (ROOT / ".github/workflows/cla.yml").read_text(encoding="utf-8")
    assert source.count("actions/checkout@") == source.count("ref: ${{ github.event.repository.default_branch }}") == 2
    assert "pull_request.head" not in source and source.count("persist-credentials: false") == 2
    scripts = [line for line in source.splitlines() if line.strip().startswith("run:")]
    assert scripts and all(line.strip() == "run: python3 .github/cla-check.py" for line in scripts)
