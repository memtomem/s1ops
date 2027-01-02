"""The Korean tutorials run as written: each `python` block, in order, in one folder, with pip's
SDK alone, prints exactly the `text` block that follows it. A block whose first line starts with
`# 참고` is shown, not run (a call to a paid API), and is only parsed."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TUTORIALS = ["TUTORIAL_LLM_ROUTING_KO.md", "TUTORIAL_CERTIFY_KO.md", "TUTORIAL_LIVE_REVIEW_KO.md", "TUTORIAL_MODEL_SWAP_KO.md", "TUTORIAL_COMPILE_SAVINGS_KO.md"]
PIP_ONLY = (
    "import sys\n"
    "for name in ('s1ops.cli', 's1ops.demo', 's1ops.registry', 's1ops.web', 'fastapi', 'starlette', 'uvicorn', 'httpx', 'pytest'):\n"
    "    sys.modules[name] = None\n"
)
BLOCK = re.compile(r"^```(\w+)\n(.*?)^```\n", re.M | re.S)


def _steps(name: str) -> list[tuple[str, str | None]]:
    """Each runnable `python` block and the `text` block right after it (`None` when there is none)."""
    text = (ROOT / "docs" / name).read_text(encoding="utf-8")
    assert not re.search(r"^[ \t]+```", text, re.M), f"{name}: an indented code fence would be skipped"
    blocks = [(m.group(1), m.group(2), m.end()) for m in BLOCK.finditer(text)]
    steps = []
    for i, (lang, body, _) in enumerate(blocks):
        if lang != "python":
            continue
        if body.startswith("# 참고"):
            ast.parse(body)
            continue
        after = blocks[i + 1] if i + 1 < len(blocks) else None
        steps.append((body, after[1] if after and after[0] == "text" else None))
    return steps


@pytest.mark.parametrize("name", TUTORIALS)
def test_a_tutorial_prints_what_it_says(name: str, tmp_path: Path) -> None:
    steps = _steps(name)
    assert steps and all(expected is not None for _, expected in steps), "every step shows its output"
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": ""}
    for n, (code, expected) in enumerate(steps, start=1):
        done = subprocess.run([sys.executable, "-c", PIP_ONLY + code], cwd=tmp_path, env=env, capture_output=True, text=True)
        assert done.returncode == 0, f"{name} step {n}: {done.stderr}"
        assert done.stdout == expected, f"{name} step {n}"


def test_the_hub_links_every_tutorial() -> None:
    hub = (ROOT / "docs" / "USE_CASES_KO.md").read_text(encoding="utf-8")
    for name in TUTORIALS:
        assert f"]({name})" in hub, name
