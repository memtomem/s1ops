"""Check the local Community image, without registry pushes or mounted user files."""
from base64 import b64encode
from contextlib import contextmanager
import hashlib
import os
import secrets
from tempfile import TemporaryDirectory
import json
from pathlib import Path
import subprocess
import sys
import time
import tomllib
from urllib.request import ProxyHandler, Request, build_opener
from urllib.error import HTTPError, URLError

ROOT = Path(__file__).resolve().parents[1]
OPTIONS = ["--pull=never", "--cap-drop=ALL", "--security-opt=no-new-privileges",
           "--read-only", "--tmpfs", "/tmp:rw,nosuid,nodev,size=128m"]


def run(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True, timeout=60).strip()


def check(image: str) -> None:
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    cli = ["docker", "run", "--rm", *OPTIONS, "--network=none", image]
    for name in ("s1", "s1ops"):
        assert run(*cli, name, "--version") == f"s1 {version}"
    tracked = run("git", "ls-files", "src").splitlines()
    expected = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in tracked}
    actual = run(*cli, "python", "-c", """
import hashlib, json, os
from pathlib import Path
assert os.getuid() != 0
base = Path("/opt/community")
print(json.dumps({str(p.relative_to(base)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in (base / "src").rglob("*") if p.is_file()}))
""")
    assert expected == json.loads(actual), "image source differs from tracked Community files"
    run(*cli, "sh", "-ec", "s1 demo /tmp/example && s1 lint check /tmp/example/questions.json")
    cid = run("docker", "run", "-d", "--rm", *OPTIONS, "-p", "127.0.0.1::8765", image)
    try:
        address = run("docker", "port", cid, "8765/tcp")
        assert address.startswith("127.0.0.1:")
        opener = build_opener(ProxyHandler({}))

        def read(path):
            with opener.open(f"http://{address}{path}", timeout=5) as response:
                return response.read()

        for attempt in range(60):
            try:
                page = read("/")
                break
            except (URLError, ConnectionError):
                if attempt == 59:
                    raise
                time.sleep(0.5)
        assert page == (ROOT / "src/s1ops/web/static/index.html").read_bytes()
        try:
            opener.open(Request(f"http://{address}/api/overview", headers={"Host": "rebound.example"}), timeout=5)
        except HTTPError as error:
            assert error.code == 403
        else:
            raise AssertionError("The demo answered another Host")
        overview = json.loads(read("/api/overview"))
        assert overview["temporary_demo"] and overview["n_records"] == 160
        sheet = json.loads(read("/api/sheet"))["sheet"]
        assert sheet["temporary_demo"] and len(sheet["items"]) == 12
        print(f"Community {version} image OK, {len(expected)} source files, demo and review ready")
    finally:
        subprocess.run(["docker", "stop", cid], check=True, stdout=subprocess.DEVNULL)


@contextmanager
def serve(image, mode, *args):
    cid = run("docker", "run", "-d", "--rm", *OPTIONS, "-p", "127.0.0.1::8765", *args, image,
              "s1", "web", "--host", "0.0.0.0", "--bridge-key-file", "/run/secret", *mode)
    try:
        address = run("docker", "port", cid, "8765/tcp")
        assert address.startswith("127.0.0.1:")
        origin = "http://" + address
        opener = build_opener(ProxyHandler({}))

        def request(path, expected, auth=None, method="GET", payload=None, headers=None):
            fields = {"Content-Type": "application/json", **(headers or {})}
            if auth is not None:
                fields["Authorization"] = "Basic " + b64encode(("s1ops:" + auth).encode()).decode()
            body = payload if isinstance(payload, bytes) else json.dumps(payload).encode() if payload is not None else None
            try:
                response = opener.open(Request(origin + path, data=body, headers=fields, method=method), timeout=10)
            except HTTPError as error:
                response = error
            with response:
                assert response.status == expected, (path, response.status)
                assert "no-store" in response.headers["cache-control"]
                return response.read()

        for attempt in range(60):
            try:
                request("/", 401)
                break
            except (URLError, ConnectionError):
                if attempt == 59:
                    raise
                time.sleep(.5)
        yield origin, request
    finally:
        run("docker", "stop", cid)


def check_bridge(image):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        secret = root / "secret"
        key = secrets.token_hex(32)
        secret.write_text(key + "\n")
        secret.chmod(0o600)
        data, state = root / "data", root / "state"
        data.mkdir()
        state.mkdir()
        user = ["--user", f"{os.getuid()}:{os.getgid()}"]
        mounts = [*user, "-v", f"{state}:/state"]
        run("docker", "run", "--rm", *OPTIONS, "--network=none", *mounts, "-v", f"{data}:/data",
            image, "sh", "-ec", """
s1 project init /state/projects.db
s1 demo sample
s1 labelaudit sheet sample/records.jsonl --states sample/states_local.jsonl \\
    --questions sample/questions.json --fit sample/fits.json \\
    -o sample/blind.md -k /tmp/answer-key.json --top 6 --controls 6
""")
        mounts += ["-v", f"{secret}:/run/secret:ro", "-v", f"{data}:/data:ro"]
        with serve(image, ["--workspace", "/data/sample", "--sheet", "/data/sample/blind.md"], *mounts) as (_, request):
            request("/api/sheet", 401)
            request("/api/sheet", 401, "incorrect")
            request("/api/sheet", 403, key, headers={"X-Forwarded-For": "127.0.0.1"})
            sheet = json.loads(request("/api/sheet", 200, key))["sheet"]
            assert sheet["memory_only"] and len(sheet["items"]) == 12 and "key" not in sheet
        config, credential = root / "reports.json", root / "token"
        config.write_text(json.dumps(dict(origin="http://127.0.0.1:1", organization="example", project="demo",
                                          token_file="/run/token", state_dir="/state")))
        credential.write_text(secrets.token_hex(32))
        for file in (config, credential):
            file.chmod(0o600)
        reports = ["--workspace", "/data/sample", "--sharing-config", "/run/reports.json"]
        with serve(image, reports, *mounts, "-v", f"{config}:/run/reports.json:ro",
                   "-v", f"{credential}:/run/token:ro") as (origin, request):
            route = "/api/sharing"
            preview = {"action": "preview", "cadence": 3600}
            request(route, 401, method="POST", payload=preview, headers={"Origin": origin})
            request(route, 403, key, "POST", preview, {"Origin": "https://example.org"})
            page = request("/", 200, key)
            assert b'data-sharing="enabled"' in page
            result = request(route, 200, key, "POST", preview, {"Origin": origin})
            assert json.loads(result)["counts"]["attempted"] == 160
            assert credential.read_bytes() not in page + result
            assert not (state / "quality-state.json").exists()
        print("Local sharing preview and origin checks OK")
        registry = "/api/registry/projects"
        mode = ["--db", "/state/projects.db"]
        with serve(image, mode, *mounts) as (origin, request):
            headers = {"Origin": origin}
            project = {"slug": "sample", "workspace_path": "/data/sample"}
            request(registry, 401)
            request(registry, 403, key, "POST", project, {"Origin": "https://example.org"})
            request(registry, 403, key, "POST", dict(project, workspace_path="/tmp"), headers)
            request(registry, 201, key, "POST", project, headers)
            request(registry + "/1", 200, key, "PATCH", {"name": "Renamed"}, headers)
        with serve(image, mode, *mounts) as (origin, request):
            assert json.loads(request(registry, 200, key))["projects"][0]["name"] == "Renamed"
            request("/p/1/api/overview", 401)
            assert json.loads(request("/p/1/api/overview", 200, key))["n_records"] == 160
            request(registry + "/1", 200, key, "DELETE", headers={"Origin": origin})
            assert (data / "sample" / "records.jsonl").is_file()
        print("Authenticated bridge OK, sheet, project changes and persistence verified")
        monitor = ["--workspace", "/data", "--monitor"]
        mounted = [*user, "-v", f"{secret}:/run/secret:ro", "-v", f"{data}:/data"]
        with serve(image, monitor, *mounted) as (origin, request):
            request("/api/monitor", 401)
            request("/", 200, key)
            csv = b"item_id,model_served,question_id,p,label\nexample,m,q,0.85,true\n"
            headers = {"Origin": origin, "Content-Type": "application/octet-stream"}
            assert json.loads(request("/api/monitor/import/csv", 200, key, "POST", csv, headers))["inserted"] == 1
            request("/api/monitor?since=1", 204, key)
            catalog = json.loads(request("/api/monitor/datasets", 200, key))
            assert catalog["items"] == [{"id": 1, "name": "default"}]
            logs = json.loads(request("/api/monitor/logs?dataset_id=1", 200, key))
            assert logs["rows"][0]["item_id"] == "example"
            request("/api/monitor/trace/1?dataset_id=2", 404, key)
            request("/api/monitor/trace/1?dataset_id=1", 200, key)
            request("/api/monitor/report/csv", 200, key)
        with serve(image, monitor, *mounted) as (_, request):
            assert json.loads(request("/api/monitor/report/json", 200, key))["groups"][0]["accuracy"] == 1
        cli = ["docker", "run", "--rm", *OPTIONS, "--network=none", *user,
               "-v", f"{data}:/data", image, "s1", "store"]
        snapshot = run(*cli, "backup", "/data", "/data/copies")
        assert json.loads(run(*cli, "verify", snapshot))["attempted"] == 1
        assert run(*cli, "restore", snapshot, "/data/recovered") == "/data/recovered/decisions.sqlite3"
        with serve(image, ["--workspace", "/data", "--monitor"], *user, "-v", f"{secret}:/run/secret:ro",
                   "-v", f"{data / 'recovered'}:/data") as (_, request):
            assert json.loads(request("/api/monitor", 200, key))["attempted"] == 1
        print("Authenticated monitor OK, import, reports and verified restore checked")


if __name__ == "__main__":
    check(sys.argv[1])
    check_bridge(sys.argv[1])
