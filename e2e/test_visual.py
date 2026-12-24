"""Each view, in both themes, against a reference picture of it taken on the E2E workflow's runner.

A picture depends on the fonts and the browser that drew it, so the references in e2e/baseline/ are
taken where they are compared, on the E2E workflow's Linux runner, and the comparison runs only where
S1_E2E_VISUAL is set (that workflow sets it). Elsewhere these tests are skipped.

To take the references again (after a change to how the page looks, or to the runner's image), run
the E2E workflow by hand with `update_baseline` checked: it writes them instead of comparing and
uploads them as the `e2e-baseline` artifact, whose files replace e2e/baseline/ in the change.

What differs from one run to the next is covered before the picture is taken (`MASKED`): the time a
view loaded and the workspace's folder, which is a new temporary one on every run. The page's clock is
fixed too (`FIXED_TIME`), since a covered text still takes its own width.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path

import pytest

from test_workbench import CONTAINER, VIEWS, _settled

E2E = Path(__file__).resolve().parent
BASELINE = E2E / "baseline"
ARTIFACTS = E2E / "artifacts" / "visual"
UPDATE = bool(os.environ.get("S1_E2E_UPDATE_BASELINE"))

# The page's text that is not the same on every run: the line saying when the view loaded, the
# workspace's path, a new temporary folder each time (the overview names it, and the simulator's
# command and Python code hold it), and the package version, which every release changes.
MASKED = ["#loaded-at", "#policy-command", "#policy-python", "#brand-version"]
FIXED_TIME = "2026-01-01T12:00:00Z"
WORKSPACE_TEXT = "text=/pytest-of-|\\/tmp\\//"

# A pixel differs when one of its channels differs by more than CHANNEL (font smoothing moves a
# glyph's edge by a few levels between runs), and a picture differs when more than RATIO of its
# pixels do, or when its size changed.
CHANNEL = 48
RATIO = 0.001

pytestmark = pytest.mark.skipif(
    not (os.environ.get("S1_E2E_VISUAL") or UPDATE),
    reason="the references are taken on the E2E workflow's runner; set S1_E2E_VISUAL there",
)

_COMPARE = """
async ([a, b, channel]) => {
  const load = src => new Promise((ok, fail) => { const i = new Image(); i.onload = () => ok(i); i.onerror = fail; i.src = src; });
  const [x, y] = await Promise.all([load(a), load(b)]);
  if (x.width !== y.width || x.height !== y.height) return {size: [[x.width, x.height], [y.width, y.height]]};
  const pixels = img => { const c = document.createElement("canvas"); c.width = img.width; c.height = img.height;
    const g = c.getContext("2d"); g.drawImage(img, 0, 0); return [c, g, g.getImageData(0, 0, c.width, c.height)]; };
  const [, , p] = pixels(x);
  const [c, g, q] = pixels(y);
  let differ = 0;
  for (let i = 0; i < p.data.length; i += 4) {
    const d = Math.max(Math.abs(p.data[i] - q.data[i]), Math.abs(p.data[i + 1] - q.data[i + 1]), Math.abs(p.data[i + 2] - q.data[i + 2]));
    if (d > channel) { differ++; q.data[i] = 255; q.data[i + 1] = 0; q.data[i + 2] = 255; q.data[i + 3] = 255; }
  }
  g.putImageData(q, 0, 0);
  return {differ, total: p.data.length / 4, diff: differ ? c.toDataURL("image/png") : null};
}
"""


def _shoot(page, workbench: str, view: str, scheme: str) -> bytes:
    # The page writes the time a view loaded into the header (`#loaded-at`). The mask covers its
    # text but not its width, which moves the header's other text: "1:53:02 AM" is narrower than
    # "10:23:40 AM", and the overview's note wrapped one line less. A fixed clock gives it one width.
    page.clock.set_fixed_time(FIXED_TIME)
    page.emulate_media(color_scheme=scheme, reduced_motion="reduce")
    page.goto(f"{workbench}/#{view}")
    _settled(page, CONTAINER[view])
    # The version comes from the header's own request; until it lands the header is narrower.
    page.wait_for_function("() => document.getElementById('brand-version').textContent !== ''")
    page.evaluate("document.fonts.ready")
    masks = [page.locator(s) for s in MASKED] + [page.locator(WORKSPACE_TEXT)]
    return page.screenshot(full_page=True, animations="disabled", caret="hide", mask=masks, mask_color="#808080")


def _data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


@pytest.mark.parametrize("scheme", ["light", "dark"])
@pytest.mark.parametrize("view", VIEWS)
def test_each_view_looks_as_its_reference(page, workbench: str, view: str, scheme: str) -> None:
    name = f"{view}-{scheme}.png"
    for old in (ARTIFACTS / name, ARTIFACTS / f"{view}-{scheme}.diff.png"):
        old.unlink(missing_ok=True)  # a failure's pictures from an earlier run
    shot = _shoot(page, workbench, view, scheme)
    if UPDATE:
        BASELINE.mkdir(exist_ok=True)
        (BASELINE / name).write_bytes(shot)
        return
    reference = BASELINE / name
    if not reference.is_file():
        pytest.fail(f"no reference picture {reference.relative_to(E2E.parent)}: run the E2E workflow with update_baseline")
    page.goto("about:blank")
    result = page.evaluate(_COMPARE, [_data_url(reference.read_bytes()), _data_url(shot), CHANNEL])
    if "size" in result or result["differ"] > RATIO * result["total"]:
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        (ARTIFACTS / name).write_bytes(shot)
        if result.get("diff"):
            (ARTIFACTS / f"{view}-{scheme}.diff.png").write_bytes(base64.b64decode(result["diff"].split(",", 1)[1]))
        summary = {k: v for k, v in result.items() if k != "diff"}
        pytest.fail(f"{name} differs from its reference: {json.dumps(summary)}; the picture and its difference are in e2e/artifacts/visual/")
