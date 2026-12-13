"""Each chart of the page has two download buttons (SVG, PNG), named for the chart they export.

What the buttons write (a standalone copy with computed colors, the page's svg left as it is) needs
a browser: e2e/test_workbench.py downloads both files."""

from __future__ import annotations

import json
import shutil

import pytest

from tests.test_web_render import _all_functions, _node

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is needed to run the page's functions")


def _figure(title: str) -> str:
    js = f"""
{_all_functions()}
const svg = svgFrame({{w: 100, h: 50, title: {json.dumps(title)}, desc: "d", details: "t1"}}, "<g></g>");
process.stdout.write(JSON.stringify(chartFigure({{svg, legend: svgLegend([{{name: "a", cls: "ser-1"}}]), caption: "c"}})));
"""
    return _node(js)


@needs_node
def test_a_figure_has_both_buttons_named_for_its_chart() -> None:
    html = _figure("Reliability of q-1")
    assert '<button type="button" class="tool" data-act="chart-svg" aria-label="SVG: Reliability of q-1">SVG</button>' in html
    assert '<button type="button" class="tool" data-act="chart-png" aria-label="PNG: Reliability of q-1">PNG</button>' in html
    # Before the legend and the chart, and the caption stays the figure's last child.
    assert html.index("chart-tools") < html.index('class="legend"') < html.index("<svg class=\"chart\"")
    assert html.endswith("</figcaption></figure>")


@needs_node
def test_a_hostile_title_stays_escaped_in_the_button_names() -> None:
    html = _figure('"><img src=x onerror=alert(1)>')
    assert "<img" not in html
    assert 'aria-label="SVG: &quot;&gt;&lt;img src=x onerror=alert(1)&gt;"' in html


@needs_node
def test_a_chart_without_a_title_is_named_chart() -> None:
    js = f"""
{_all_functions()}
process.stdout.write(JSON.stringify(chartTools("<svg></svg>")));
"""
    assert 'aria-label="SVG: chart"' in _node(js)
