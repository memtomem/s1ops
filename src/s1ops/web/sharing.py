"""Private local state for an explicitly approved workspace. No browser-supplied URLs."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import stat
import tempfile
import threading
import time

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from s1ops.bridges.sharing import Quality, Sharing
from s1ops.contracts.records import read_records
from s1ops.web.bridge import authenticated, within_data

NOTICE = "quality-consent/2"
RETENTION = (1, 7, 14, 30)
INTERVALS = (0, 3600, 86400, 604800)
POLL_SECONDS = 60
_now = time.time
NO_STORE = {"Cache-Control": "no-store"}


def private_text(path: Path) -> str:
    if not path.is_absolute() or path.is_symlink() or within_data(str(path)):
        raise ValueError("Mount private files outside /data")
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_size > 8192:
        raise ValueError("Use a private regular file (0600)")
    return path.read_text(encoding="utf-8").strip()


class Reports:
    def __init__(self, config: Path, records: Path):
        settings = json.loads(private_text(config))
        if not isinstance(settings, dict) or set(settings) != {"origin", "organization", "project", "token_file", "state_dir"} or not all(
            isinstance(x, str) and x for x in settings.values()
        ):
            raise ValueError("Invalid sharing configuration")
        self.client = Sharing(settings["origin"], settings["organization"], settings["project"])
        self.token = Path(settings["token_file"])
        self.records = records
        self.destination = self.client.origin + self.client.path
        directory = Path(settings["state_dir"])
        if not directory.is_absolute() or not directory.is_dir() or within_data(str(directory)):
            raise ValueError("Use a dedicated writable state directory outside /data")
        self.path = directory / "quality-state.json"
        if self.path.resolve() in {config.resolve(), self.token.resolve()}:
            raise ValueError("Choose a separate state path")
        if self.token.resolve() == config.resolve():
            raise ValueError("Use a separate access token")
        private_text(self.token)
        self.scope = hashlib.sha256(json.dumps([self.destination, str(records.absolute())]).encode()).hexdigest()
        self.lock = threading.Lock()
        self.previews = {}
        self.error = ""
        self.state = {}
        if self.path.exists():
            saved = json.loads(private_text(self.path))
            if (not isinstance(saved, dict) or saved.get("scope") != self.scope
                    or not isinstance(saved.get("receipt"), str)
                    or not re.fullmatch("[a-f0-9]{64}", saved["receipt"])
                    or saved.get("mode") not in ("active", "pending", "stopping", "stopped", "expired")
                    or type(saved.get("cadence")) is not int or saved.get("cadence") not in INTERVALS):
                raise ValueError("Invalid saved approval")
            if saved["mode"] == "active" and not self._valid_times(saved, saved["cadence"]):
                raise ValueError("Invalid state or changed destination. Use a dedicated state directory")
            self.state = saved

    def _save(self, **state):
        # Never resume a stopped job because a remote request failed.
        self.state = {**state, "scope": self.scope}
        with tempfile.NamedTemporaryFile("w", dir=self.path.parent, delete=False) as f:
            try:
                json.dump(self.state, f)
                f.flush()
                os.fsync(f.fileno())
                os.replace(f.name, self.path)
            finally:
                Path(f.name).unlink(missing_ok=True)

    def _change(self, **fields):
        self._save(**{**self.state, **fields})

    def _post(self, action, **data):
        return self.client._post(private_text(self.token), action, receipt=self.state["receipt"], **data)

    def _policy(self, token, **fields):
        policy = self.client._post(token, "policy", **fields)
        if (policy.get("notice") != NOTICE or type(policy.get("revision")) is not int
                or not 0 < policy["revision"] < 2**53 or type(policy.get("days")) is not int
                or policy["days"] not in RETENTION or not isinstance(policy.get("note"), str)
                or len(policy["note"]) > 160):
            raise ValueError("Incompatible sharing policy")
        return {k: policy[k] for k in ("notice", "revision", "days", "note")}

    def _history(self, before):
        if type(before) is not int or not 0 <= before < 2**53:
            raise ValueError("Invalid history cursor")
        reply = self.client._post(private_text(self.token), "history", before=before)
        events = reply["events"]
        if not isinstance(events, list) or len(events) > 8 or type(reply["before"]) is not int:
            raise ValueError("Invalid sharing history")
        # Do not forward arbitrary service responses into the local browser.
        safe = []
        for event in events:
            if not isinstance(event, dict) or not isinstance(event.get("details"), dict):
                raise ValueError("Invalid sharing history")
            details = {k: v for k, v in event["details"].items()
                       if k in ("days", "revision", "expires", "cadence") and type(v) is int}
            safe.append(dict(at=str(event["at"])[:32], event=str(event["event"])[:32], **details))
        return dict(events=safe, before=reply["before"])

    def _summary(self):
        if self.records.is_symlink() or not self.records.is_file() or not within_data(str(self.records)):
            raise ValueError("Missing local records")
        return Quality.summarize(read_records(self.records)).counts()

    @staticmethod
    def _digest(counts):
        packet = json.dumps(counts, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(packet.encode()).hexdigest()

    @staticmethod
    def _valid_times(data, cadence):
        latest, expiry, due = data.get("received"), data.get("expires"), data.get("due")
        return (type(latest) is int and type(expiry) is int and 0 < latest < expiry
                and (due is None or (cadence > 0 and type(due) is int and due == latest + cadence)))

    def _send(self, counts):
        result = self._post("publish", counts=counts)
        if result.get("accepted") is not True or not self._valid_times(result, self.state["cadence"]):
            raise ValueError("Unconfirmed report")
        self._change(mode="active", received=result["received"], due=result["due"], expires=result["expires"])
        self.error = ""

    def _check(self):
        status = self._post("check")
        if status.get("active") is False:
            self._change(mode="expired" if status.get("expired") is True else "stopped", due=None)
            return False
        if status.get("active") is not True or status.get("cadence") != self.state["cadence"]:
            raise ValueError("Inconsistent consent")
        if status.get("received") is None:
            self._change(mode="pending", due=None)
            return False
        if not self._valid_times(status, self.state["cadence"]):
            raise ValueError("Inconsistent schedule")
        self._change(mode="active", due=status["due"], received=status["received"], expires=status["expires"])
        return status.get("ready") is True

    def tick(self):
        with self.lock:
            state = self.state
            if state.get("mode") != "active" or not state["cadence"] or not state.get("due"):
                return
            if not state["due"] <= _now() < state["expires"]:
                return
            try:
                # Verify the grant before reading records. The service checks it again at commit.
                if self._check():
                    self._send(self._summary())
                else:
                    self.error = ""
            except (ValueError, OSError, KeyError, TypeError, RecursionError, OverflowError):
                self.error = "Scheduled update failed. Check your credentials, connection and local records."

    def _result(self):
        result = {k: self.state.get(k) for k in ("mode", "cadence", "received", "expires", "due", "revision", "days", "notice")}
        if result["mode"] == "active" and result["expires"] <= _now():
            result.update(mode="expired", due=None)
        return dict(result, destination=self.destination, issue=self.error, source=str(self.records))

    def control(self, body):
        with self.lock:
            action = body.get("action")
            cadence = body.get("cadence")
            if action == "status" and set(body) == {"action"}:
                return self._result()
            if action == "history" and set(body) == {"action", "before"}:
                return self._history(body["before"])
            if action == "notice" and set(body) == {"action", "revision"}:
                if type(body["revision"]) is not int or not 0 < body["revision"] < 2**53:
                    raise ValueError("Invalid revision")
                return self._policy(private_text(self.token), revision=body["revision"])
            if action in ("preview", "review", "approve"):
                if type(cadence) is not int or cadence not in INTERVALS:
                    raise ValueError("Unsupported schedule")
                if self.state.get("mode") in ("stopping", "pending", "active", "expired"):
                    raise ValueError("Resolve the previous request first")
                counts = self._summary()
                if action == "preview" and set(body) == {"action", "cadence"}:
                    return dict(self._result(), counts=counts)
                days = body.get("days")
                if type(days) is not int or days not in RETENTION:
                    raise ValueError("Choose a retention period")
                digest = self._digest(counts)
                # An operator changing credentials must not retarget a pending approval.
                credential = private_text(self.token)
                binding = hashlib.sha256(credential.encode()).digest()
                if action == "review" and set(body) == {"action", "cadence", "days"}:
                    policy = self._policy(credential)
                    days = min(days, policy["days"])
                    nonce = secrets.token_hex(32)
                    if len(self.previews) >= 32:
                        self.previews.pop(next(iter(self.previews)))
                    self.previews[nonce] = cadence, digest, binding, days, policy["revision"], time.monotonic() + 300
                    return dict(self._result(), counts=counts, approval=nonce, policy=policy, days=days)
                if (action != "approve" or set(body) != {"action", "cadence", "approval", "confirmed", "days"}
                        or body["confirmed"] is not True or not isinstance(body["approval"], str)):
                    raise ValueError("Explicit confirmation required")
                expected = self.previews.pop(body["approval"], None)
                if not expected or expected[:4] != (cadence, digest, binding, days) or expected[5] < time.monotonic():
                    raise HTTPException(409, "Preview changed or expired. Review the latest counts again.")
                terms = dict(days=days, revision=expected[4], notice=NOTICE)
                self.previews.clear()
                self._save(mode="pending", receipt=secrets.token_hex(32), cadence=cadence, **terms)
                granted = self.client._post(credential, "enable", receipt=self.state["receipt"], digest=digest,
                                            cadence=cadence, audience="project-writers", **terms)
                if granted.get("enabled") is not True or any(granted.get(k) != v for k, v in terms.items()):
                    raise ValueError("Consent not confirmed")
                self._send(counts)
            elif action == "withdraw" and self.state and set(body) == {"action"}:
                self.previews.clear()
                self.error = ""
                try:
                    self._change(mode="stopping", due=None)
                except OSError:
                    # Still try to disable the grant remotely if local storage failed.
                    self.error = "Cannot save withdrawal. Keep this instance running and retry before restarting."
                if self._post("withdraw").get("active") is not False:
                    raise ValueError("Withdrawal not confirmed")
                self._change(mode="stopped", due=None)
                self.error = ""
            elif action == "sync" and self.state and self.state["mode"] != "stopping" and set(body) == {"action"}:
                self._check()
                self.error = ""
            else:
                raise ValueError("Unsupported sharing action")
            return self._result()

    @asynccontextmanager
    async def lifespan(self, app):
        stop = asyncio.Event()

        async def work():
            while not stop.is_set():
                try:
                    await asyncio.wait_for(stop.wait(), timeout=POLL_SECONDS)
                except TimeoutError:
                    await asyncio.to_thread(self.tick)

        worker = asyncio.create_task(work())
        try:
            yield
        finally:
            stop.set()
            await worker

    async def endpoint(self, request: Request):
        if not authenticated(request.scope):
            raise HTTPException(403, "Authenticated bridge required")
        if request.headers.getlist("content-type") != ["application/json"]:
            raise HTTPException(415, "JSON required")
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > 1024:
                raise HTTPException(413, "Request too large")
            data.extend(chunk)
        try:
            body = json.loads(data)
            if not isinstance(body, dict):
                raise ValueError
            result = await run_in_threadpool(self.control, body)
        except (OSError, ValueError, KeyError, TypeError, RecursionError, OverflowError):
            # Never expose record errors, response bodies, secrets or paths to clients.
            raise HTTPException(400, "Action not confirmed. Check at least 20 records, credentials and connection.") from None
        return JSONResponse(result, headers=NO_STORE)
