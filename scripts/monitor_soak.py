"""Bounded local smoke/soak of the authenticated monitor against disposable decisions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import httpx

from s1ops import DecisionStore, build_record


def serve(root, fd):
    import uvicorn
    from s1ops.web.bridge import BridgeAuth
    from s1ops.web.monitor import create_monitor
    from s1ops.web.security import SecurityHeaders

    app = SecurityHeaders(BridgeAuth(create_monitor(root), sys.stdin.buffer.readline().strip()))
    uvicorn.run(app, fd=fd, proxy_headers=False, access_log=False, log_level="error")


def usage(pid):
    rss = int(subprocess.check_output(["ps", "-p", str(pid), "-o", "rss="]))
    if sys.platform == "darwin":
        lines = subprocess.check_output(["lsof", "-nP", "-a", "-p", str(pid), "-Ff"]).splitlines()
        handles = sum(line.startswith(b"f") and line[1:].isdigit() for line in lines)
    else:
        handles = len(os.listdir(f"/proc/{pid}/fd"))
    return {"rss_mib": round(rss / 1024, 3), "open_files": handles}


def example(i):
    dataset = f"shop-{i % 18:02}"
    data = dict(item_id=f"{dataset}-{i}", dataset=dataset, primitive="noul", question_id="q",
                model_requested="m", trace_id=f"batch-{i // 54}")
    if i % 37 == 0:
        return build_record(**data, model_served=None, error_code="TIMEOUT")
    return build_record(**data, model_served="m", label=bool(i % 2), answer={"p": .8}, latency_ms=i % 1000)


def check_recovery(store, offset):
    with TemporaryDirectory() as scratch:
        backup = DecisionStore.backup(store.path.parent, scratch)
        info = DecisionStore.verify_backup(backup)
        assert info["attempted"] in (offset, offset + 18)
        restored = Path(scratch) / "restored"
        DecisionStore.restore(backup, restored)
        report = DecisionStore(restored).report()
        assert report["attempted"] == info["attempted"]
        assert report["revision"] == info["revision"]
        return info["attempted"]


def exercise(url, key, pid, store, seconds):
    with httpx.Client(base_url=url, auth=("s1ops", key), trust_env=False, timeout=12) as client:
        for _ in range(150):
            try:
                catalog = client.get("/api/monitor/datasets").raise_for_status().json()["items"]
                break
            except httpx.ConnectError:
                time.sleep(.1)
        else:
            raise RuntimeError("Monitor did not start")
        assert len(catalog) == 18

        def visit(i):
            ds = catalog[i % 18]
            params = {"dataset_id": ds["id"]}
            result = client.get("/api/monitor", params=params).raise_for_status().json()
            assert result["dataset"] == ds["name"]
            result = client.get("/api/monitor/logs", params=params).raise_for_status().json()
            assert len(result["rows"]) == 25
            assert all(row["item_id"].startswith(ds["name"] + "-") for row in result["rows"])
            ident = result["rows"][0]["id"]
            trace = client.get(f"/api/monitor/trace/{ident}", params=params).raise_for_status().json()
            assert trace["steps"] and all(r["item_id"].startswith(ds["name"] + "-") for r in trace["steps"])
            other = catalog[(i+1) % 18]["id"]
            assert client.get(f"/api/monitor/trace/{ident}", params={"dataset_id": other}).status_code == 404

        start = time.monotonic()
        cycles = 0
        next_sample = 0
        recovered = []
        with ThreadPoolExecutor(max_workers=6) as pool:
            while time.monotonic() - start < seconds:
                offset = 100000 + cycles * 18
                snapshot = pool.submit(check_recovery, store, offset) if not recovered else None
                write = pool.submit(store.sync, (example(j) for j in range(offset, offset + 18)))
                list(pool.map(visit, range(cycles * 4, cycles * 4 + 4)))
                assert write.result().inserted == 18
                if snapshot is not None:
                    recovered.append(snapshot.result())
                cycles += 1
                elapsed = time.monotonic() - start
                if elapsed >= next_sample:
                    print(json.dumps({"elapsed": round(elapsed, 2), "visits": cycles*4, **usage(pid)}), flush=True)
                    next_sample += 15
                time.sleep(.35)
        count = client.get("/api/monitor").raise_for_status().json()["attempted"]
        assert count == 100000 + 18 * cycles
        recovered.append(check_recovery(store, count))
        assert recovered[-1] == count
        print(json.dumps({"complete": True, "restored": recovered, "seconds": round(time.monotonic()-start, 2),
                          "attempted": count, "visits": cycles*4, "requests": cycles*16+2,
                          **usage(pid)}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=300)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 86400:
        parser.error("Choose 1 to 86400 seconds")
    with TemporaryDirectory() as root, socket.socket() as sock:
        store = DecisionStore(root)
        store.sync(example(i) for i in range(100000))
        sock.bind(("127.0.0.1", 0))
        key = secrets.token_hex(32)
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "--child", root, str(sock.fileno())]
        with subprocess.Popen(command, pass_fds=(sock.fileno(),), stdin=subprocess.PIPE) as proc:
            try:
                proc.stdin.write(key.encode() + b"\n")
                proc.stdin.close()
                exercise(f"http://127.0.0.1:{sock.getsockname()[1]}", key, proc.pid, store, args.seconds)
            finally:
                proc.terminate()
                proc.wait(timeout=15)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        serve(sys.argv[2], int(sys.argv[3]))
    else:
        main()
