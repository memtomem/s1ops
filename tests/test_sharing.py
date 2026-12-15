import json
import secrets

import pytest

from s1ops.bridges.sharing import Quality, Sharing
from s1ops.contracts.records import read_records
from s1ops.demo import generate_workspace


def test_preview_is_offline_and_bound_to_target_and_summary(tmp_path, monkeypatch):
    rows = read_records(generate_workspace(tmp_path)["records"])
    summary = Quality.summarize(rows)
    assert summary.attempted == 160
    with pytest.raises(ValueError):
        Quality.summarize(rows[:19]).counts()
    monkeypatch.setattr(Sharing, "_post", lambda *a, **kw: pytest.fail("unexpected network"))
    target = Sharing("https://example.org", "acme", "tickets")
    details = target.preview(summary)
    assert set(details["counts"]) == {"attempted", "failed", "measured", "slow", "labeled", "errors"}
    assert rows[0].item_id not in json.dumps(details)
    for client, report in ((Sharing(target.origin, "acme", "other"), summary),
                           (target, Quality.summarize(rows[:-1]))):
        with pytest.raises(ValueError):
            client.send(report, approval=details["approval"], token="unused")


@pytest.mark.parametrize("origin", ["http://example.org", "https://user:pass@example.org",
                                     "https://example.org/path", "https://example.org?param",
                                     "https://example.org#hash", "https://example.org:70000"])
def test_rejects_ambiguous_targets(origin):
    with pytest.raises(ValueError):
        Sharing(origin, "acme", "refunds")


def test_no_report_without_receipt(monkeypatch):
    sent = []

    def reply(self, token, action, **data):
        sent.append((action, set(data)))
        return {}

    monkeypatch.setattr(Sharing, "_post", reply)
    target = Sharing("https://example.org", "acme", "tickets")
    report = Quality(40, 0, 40, 2, 40, 10)
    with pytest.raises(ValueError):
        target.send(report, approval=target.preview(report)["approval"], token=secrets.token_hex(32))
    assert sent == [("grant", {"digest", "nonce"})]
