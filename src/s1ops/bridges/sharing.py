"""Optional, explicit sharing of a single aggregate. Imports and previews do no I/O."""
from __future__ import annotations

import hashlib
import http.client
import json
import re
import secrets
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from urllib.parse import urlsplit

from s1ops.contracts.records import Record, as_records

PURPOSE = "project-quality/1"
MINIMUM = 20


def _encode(data: dict) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


@dataclass(frozen=True)
class Quality:
    attempted: int
    failed: int
    measured: int
    slow: int
    labeled: int
    errors: int

    @classmethod
    def summarize(cls, records: Iterable[Record | dict]) -> Quality:
        """Slow means at least 1000 ms. Errors compare the top class with known labels: a row's
        raw one, and a `Record`'s as it was read."""
        attempted = failed = measured = slow = labeled = errors = 0
        for row in as_records(records):
            attempted += 1
            if row.model_served is None:
                failed += 1
                continue
            latency = row.raw.get("latency_ms")
            if latency is not None:
                measured += 1
                slow += int(latency >= 1000)
            if row.label is not None:
                labeled += 1
                prediction = row.classes[max(range(len(row.probs)), key=row.probs.__getitem__)]
                errors += int(prediction != row.label)
        if measured < MINIMUM:
            measured = slow = 0
        if labeled < MINIMUM:
            labeled = errors = 0
        return cls(attempted, failed, measured, slow, labeled, errors)

    def counts(self) -> dict[str, int]:
        counts = asdict(self)
        if (type(self) is not Quality or any(type(v) is not int or not 0 <= v <= 10**9 for v in counts.values())
                or self.attempted < MINIMUM or self.failed > self.attempted
                or not self.slow <= self.measured <= self.attempted - self.failed
                or not self.errors <= self.labeled <= self.attempted - self.failed
                or 0 < self.measured < MINIMUM or 0 < self.labeled < MINIMUM):
            raise ValueError("Expected aggregate counts from at least 20 attempts")
        return counts


@dataclass(frozen=True)
class Sharing:
    """One explicit approval per snapshot. No background worker, retries or stored credentials."""
    origin: str
    organization: str
    project: str

    def __post_init__(self):
        if not re.fullmatch(r"(?:https://[a-z0-9][a-z0-9.-]*|http://127\.0\.0\.1)(?::[1-9][0-9]{0,4})?", self.origin):
            raise ValueError("Use an HTTPS origin or a local test server on 127.0.0.1")
        urlsplit(self.origin).port  # Validate the TCP port before asking for credentials.
        if not all(re.fullmatch("[a-z0-9][a-z0-9_-]{0,62}", s) for s in (self.organization, self.project)):
            raise ValueError("Invalid organization or project")

    @property
    def path(self) -> str:
        return f"/api/projects/{self.organization}/{self.project}/quality-sharing"

    def preview(self, summary: Quality) -> dict:
        return self._preview(summary, secrets.token_hex(16))

    def _preview(self, summary: Quality, nonce: str) -> dict:
        details = {"destination": self.origin + self.path, "purpose": PURPOSE, "counts": Quality.counts(summary)}
        return {**details, "approval": nonce + "." + hashlib.sha256(nonce.encode() + _encode(details)).hexdigest()}

    def _post(self, token: str, action: str, **data) -> dict:
        if not re.fullmatch(r"[A-Za-z0-9_-]{20,256}", token):
            raise ValueError("Invalid access token")
        url = urlsplit(self.origin)
        # Direct requests only. Never forward the token to a redirect or an environment proxy.
        transport = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        conn = transport(url.hostname, url.port, timeout=8)
        try:
            conn.request("POST", self.path, _encode({"action": action, "purpose": PURPOSE, **data}),
                         {"Authorization": "Bearer " + token, "Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status != 200:
                raise ValueError(f"Sharing {action} refused (HTTP {response.status})")
            payload = json.loads(response.read(4097))
            if not isinstance(payload, dict) or payload.get("purpose") != PURPOSE:
                raise ValueError("Invalid sharing response")
            return payload
        except (OSError, http.client.HTTPException, json.JSONDecodeError, UnicodeError, RecursionError):
            raise ValueError(f"Could not confirm sharing {action}. Check status before retrying") from None
        finally:
            conn.close()

    def send(self, summary: Quality, *, approval: str, token: str) -> None:
        if not isinstance(approval, str) or not re.fullmatch(r"[0-9a-f]{32}\.[0-9a-f]{64}", approval):
            raise ValueError("Preview the snapshot and supply its approval")
        nonce = approval[:32]
        details = self._preview(summary, nonce)
        if approval != details["approval"]:
            raise ValueError("Preview and approve this exact destination and snapshot first")
        counts = details["counts"]
        digest = hashlib.sha256(_encode(counts)).hexdigest()
        result = self._post(token, "grant", digest=digest, nonce=nonce)
        receipt = result.get("receipt")
        if not isinstance(receipt, str) or not re.fullmatch("[0-9a-f]{32}", receipt):
            raise ValueError("Consent was not confirmed")
        result = self._post(token, "submit", receipt=receipt, counts=counts)
        if result.get("accepted") is not True:
            raise ValueError("Report was not confirmed")

    def status(self, *, token: str) -> dict:
        return self._post(token, "status")

    def revoke(self, *, token: str) -> None:
        if self._post(token, "revoke").get("active") is not False:
            raise ValueError("Revocation was not confirmed")
