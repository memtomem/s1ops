    // --- chart kit ----------------------------------------------------------------------------
    // Pure string builders. SVG is markup text for innerHTML (no namespace URI is needed or
    // allowed); marks take CSS classes whose colors are the theme's tokens, never a literal color.
    // Every string from the server reaching a builder is escaped by it.

    // A finite number, else NaN, so a mark at a non-number is left out rather than drawn at 0.
    function finite(v) {
      return typeof v === "number" && Number.isFinite(v) ? v : NaN;
    }

    // A pixel coordinate for an SVG attribute.
    function px(v) {
      return Number.isFinite(v) ? v.toFixed(1) : "0";
    }

    // The linear map of [d0, d1] onto [r0, r1]. Two finite ends whose span overflows to Infinity
    // (-1e308..1e308) are mapped at half scale, so a value at the top end is not Infinity/Infinity.
    function scaleLinear(d0, d1, r0, r1) {
      if (!Number.isFinite(d1 - d0) && Number.isFinite(d0) && Number.isFinite(d1)) {
        const half = d1 / 2 - d0 / 2;
        return v => r0 + (v / 2 - d0 / 2) / half * (r1 - r0);
      }
      const span = d1 - d0 || 1;
      return v => r0 + (v - d0) / span * (r1 - r0);
    }

    // About `count` round values covering [lo, hi], stepped by 1, 2 or 5 times a power of ten. A
    // range too narrow for float64 to hold distinct ticks (its step under a billionth of its
    // magnitude) is one tick, so the index stays a safe integer and the loop ends.
    function niceTicks(lo, hi, count) {
      if (![lo, hi, count].every(Number.isFinite) || count < 1) return [];
      if (hi <= lo) return [lo];
      const raw = hi / count - lo / count;  // (hi - lo) can overflow to Infinity
      const mag = Math.pow(10, Math.floor(Math.log10(raw)));
      const step = [1, 2, 5, 10].map(m => m * mag).find(s => s >= raw * (1 - 1e-9));
      if (!(step > 0) || !Number.isFinite(step) || step < Math.max(Math.abs(lo), Math.abs(hi)) * 1e-9) return [lo];
      const first = Math.ceil(lo / step - 1e-9);
      const ticks = [];
      // Bounded in steps: `hi + step * 1e-9` near the largest number is Infinity, and so is the
      // last tick, so a bound in values never ended (`hi / step` cannot overflow, by the check above).
      for (let k = 0; first + k <= hi / step + 1e-9; k++) ticks.push(Number(((first + k) * step).toPrecision(12)));
      return ticks;
    }

    // The first multiple of the tick step at or above `v`: an axis end that is itself a tick.
    function niceMax(v, count) {
      const ticks = niceTicks(0, v, count);
      if (ticks.length < 2) return v;
      const step = ticks[1] - ticks[0];
      // A rounded end past the largest number is Infinity: `v` itself is the end then. (One a
      // twelfth digit below `v` is kept, as before: the axis is drawn to it.)
      const end = Number((Math.ceil(v / step - 1e-9) * step).toPrecision(12));
      return Number.isFinite(end) ? end : v;
    }

    // An SVG chart: its viewBox, and a title and description (its accessible name and summary).
    // Its marks take no focus: `details`, the DOM id of the table holding the same values, is the
    // keyboard and screen-reader path (aria-details), so every chart needs one.
    function svgFrame(spec, body) {
      const details = spec.details ? ` aria-details="${escAttr(spec.details)}"` : "";
      return `<svg class="chart" viewBox="0 0 ${Number(spec.w)} ${Number(spec.h)}" role="img"${details}><title>${esc(spec.title)}</title><desc>${esc(spec.desc)}</desc>${body}</svg>`;
    }

    // A tick's label: `digits` places, or scientific notation where the fixed form would be too
    // wide to sit beside the axis (more than 4 places, or a million and up): "0.0005", then "5e-5".
    function tickLabel(v, digits) {
      if (typeof v !== "number" || !Number.isFinite(v)) return uiText("N/A", "해당 없음");
      if (digits > 4 || Math.abs(v) >= 1e6) return v === 0 ? "0" : v.toExponential(1).replace(".0e", "e");
      return v.toFixed(digits);
    }

    // Hairline gridlines at the ticks, the two axis lines, tick labels and the axis names. `digits`
    // are the tick labels' places (`yDigits` for the y axis alone); `nameGap` is how far left of the
    // axis the y name sits, and it grows to clear the widest y label (10px monospace digits).
    function svgAxes(ax) {
      const digits = ax.digits === undefined ? 1 : ax.digits;
      const fmt = v => esc(tickLabel(v, digits));
      const fmtY = v => esc(tickLabel(v, ax.yDigits === undefined ? digits : ax.yDigits));
      const widest = ax.yTicks.reduce((m, t) => Math.max(m, fmtY(t).length), 0);
      const nameGap = Math.max(ax.nameGap === undefined ? 34 : ax.nameGap, 6 + widest * 6.1 + 8);
      const xs = ax.xTicks.map(t => `<line class="grid" x1="${px(ax.x(t))}" y1="${px(ax.top)}" x2="${px(ax.x(t))}" y2="${px(ax.bottom)}" /><text x="${px(ax.x(t))}" y="${px(ax.bottom + 14)}" text-anchor="middle">${fmt(t)}</text>`).join("");
      const ys = ax.yTicks.map(t => `<line class="grid" x1="${px(ax.left)}" y1="${px(ax.y(t))}" x2="${px(ax.right)}" y2="${px(ax.y(t))}" /><text x="${px(ax.left - 6)}" y="${px(ax.y(t) + 3)}" text-anchor="end">${fmtY(t)}</text>`).join("");
      const midY = (ax.top + ax.bottom) / 2;
      return `<g>${xs}${ys}<line class="axis" x1="${px(ax.left)}" y1="${px(ax.bottom)}" x2="${px(ax.right)}" y2="${px(ax.bottom)}" /><line class="axis" x1="${px(ax.left)}" y1="${px(ax.top)}" x2="${px(ax.left)}" y2="${px(ax.bottom)}" />` +
        `<text class="axis-name" x="${px((ax.left + ax.right) / 2)}" y="${px(ax.bottom + 30)}" text-anchor="middle">${esc(ax.xName)}</text>` +
        `<text class="axis-name" transform="translate(${px(ax.left - nameGap)} ${px(midY)}) rotate(-90)" text-anchor="middle">${esc(ax.yName)}</text></g>`;
    }

    // A 2px line through points ({x, y} in pixels); none for fewer than two.
    function svgLine(points, cls, dashed) {
      const pts = points.filter(p => Number.isFinite(p.x) && Number.isFinite(p.y));
      if (pts.length < 2) return "";
      return `<polyline class="line ${escAttr(cls)}${dashed ? " dashed" : ""}" points="${pts.map(p => px(p.x) + "," + px(p.y)).join(" ")}" />`;
    }

    // Markers (a circle of r 4, a square, a diamond, or a "small" circle of r 2.5), ringed in the
    // surface color, each under a larger transparent hit target carrying its tooltip; a point
    // without a `tip` gets no target (another layer answers the pointer there).
    function svgDots(points, cls, shape) {
      return points.filter(p => Number.isFinite(p.x) && Number.isFinite(p.y)).map(p => {
        let mark = `<circle class="dot ${escAttr(cls)}" cx="${px(p.x)}" cy="${px(p.y)}" r="${shape === "small" ? "2.5" : "4"}" />`;
        if (shape === "square") mark = `<rect class="dot ${escAttr(cls)}" x="${px(p.x - 4)}" y="${px(p.y - 4)}" width="8" height="8" />`;
        if (shape === "diamond") mark = `<path class="dot ${escAttr(cls)}" d="M${px(p.x)} ${px(p.y - 5)}L${px(p.x + 5)} ${px(p.y)}L${px(p.x)} ${px(p.y + 5)}L${px(p.x - 5)} ${px(p.y)}Z" />`;
        return p.tip === undefined ? mark : `${mark}<circle class="hit" cx="${px(p.x)}" cy="${px(p.y)}" r="10" data-tip="${esc(p.tip)}" />`;
      }).join("");
    }

    // Hover targets alone ({x, y, tip} in pixels), for marks drawn without their own.
    function svgHits(points) {
      return points.filter(s => Number.isFinite(s.x) && Number.isFinite(s.y)).map(s =>
        `<circle class="hit" cx="${px(s.x)}" cy="${px(s.y)}" r="10" data-tip="${esc(s.tip)}" />`
      ).join("");
    }

    // The area between two bounds ({x, y0, y1} in pixels) along x; none for fewer than two points.
    function svgBand(points, cls) {
      const pts = points.filter(p => [p.x, p.y0, p.y1].every(Number.isFinite));
      if (pts.length < 2) return "";
      const there = pts.map(p => px(p.x) + " " + px(p.y1));
      const back = pts.slice().reverse().map(p => px(p.x) + " " + px(p.y0));
      return `<path class="area ${escAttr(cls)}" d="M${there.concat(back).join("L")}Z" />`;
    }

    // A line chart's hover layer: one transparent rectangle over the plot (`box`: left, right, top,
    // bottom) carrying every point's x and tooltip ({x, tip} in pixels), after the crosshair that
    // moveTip moves to the point it picks. The pointer reads the point nearest in x (plotPick),
    // however close its neighbours are: there are no per-point targets to overlap, to round away
    // or to cross the plot's sides. Points written at one x are one entry naming each.
    function svgHoverPlot(points, box) {
      const entries = [];
      points.filter(p => Number.isFinite(p.x)).sort((a, b) => a.x - b.x).forEach(p => {
        const x = Number(px(p.x));
        const last = entries[entries.length - 1];
        // As esc() would show it, before it is JSON: an escape written into the JSON would be read back as the character.
        if (last && last[0] === x) last[1] += "\n\n" + shownText(p.tip);
        else entries.push([x, shownText(p.tip)]);
      });
      if (!entries.length) return "";
      return `<line class="cross" x1="0" y1="${px(box.top)}" x2="0" y2="${px(box.bottom)}" visibility="hidden" />` +
        `<rect class="hit plot" x="${px(box.left)}" y="${px(box.top)}" width="${px(box.right - box.left)}" height="${px(box.bottom - box.top)}" data-points="${escAttr(JSON.stringify(entries))}" />`;
    }

    // The entry of a hover plot ([x, tip] pairs) nearest to x, the first of two equally near; null
    // for none.
    function plotPick(entries, x) {
      const i = nearestIndex(entries.map(e => ({x: e[0], y: 0})), x, 0);
      return i < 0 ? null : entries[i];
    }

    // A pointer's x in a chart's own coordinates: the chart is drawn `viewWidth` wide and shown
    // `boxWidth` wide from `boxLeft`.
    function chartX(clientX, boxLeft, boxWidth, viewWidth) {
      return boxWidth > 0 ? (clientX - boxLeft) / boxWidth * viewWidth : NaN;
    }

    // At most `limit` of `items`, evenly spaced with both ends, and the one at index `keep` (-1 for
    // none): what a long curve offers the pointer. Every item when there are no more than `limit`.
    function thinned(items, limit, keep) {
      if (items.length <= limit) return items.slice();
      const picked = new Set();
      for (let i = 0; i < limit; i++) picked.add(Math.round(i * (items.length - 1) / (limit - 1)));
      if (keep >= 0 && keep < items.length) picked.add(keep);
      return Array.from(picked).sort((a, b) => a - b).map(i => items[i]);
    }

    // Vertical intervals ({x, y0, y1} in pixels) with short caps.
    function svgWhiskers(items, cls) {
      return items.filter(w => [w.x, w.y0, w.y1].every(Number.isFinite)).map(w =>
        `<path class="whisker ${escAttr(cls)}" d="M${px(w.x)} ${px(w.y0)}V${px(w.y1)}M${px(w.x - 3)} ${px(w.y0)}H${px(w.x + 3)}M${px(w.x - 3)} ${px(w.y1)}H${px(w.x + 3)}" />`
      ).join("");
    }

    // Horizontal intervals ({y, x0, x1} in pixels) with short caps.
    function svgWhiskersH(items, cls) {
      return items.filter(w => [w.y, w.x0, w.x1].every(Number.isFinite)).map(w =>
        `<path class="whisker ${escAttr(cls)}" d="M${px(w.x0)} ${px(w.y)}H${px(w.x1)}M${px(w.x0)} ${px(w.y - 3)}V${px(w.y + 3)}M${px(w.x1)} ${px(w.y - 3)}V${px(w.y + 3)}" />`
      ).join("");
    }

    // Bars ({x0, x1, y0 (baseline), y1, tip} in pixels), inset 1px a side so touching bars keep a
    // 2px surface gap, and never under 2px wide (a bin whose scores are all one value).
    function svgBars(items, cls) {
      return items.filter(b => [b.x0, b.x1, b.y0, b.y1].every(Number.isFinite)).map(b => {
        let x = Math.min(b.x0, b.x1) + 1, w = Math.abs(b.x1 - b.x0) - 2;
        if (w < 2) {
          x = (b.x0 + b.x1) / 2 - 1;
          w = 2;
        }
        const top = Math.min(b.y0, b.y1), h = Math.abs(b.y0 - b.y1);
        return `<rect class="bar ${escAttr(cls)}" x="${px(x)}" y="${px(top)}" width="${px(w)}" height="${px(Math.max(h, 1))}" data-tip="${esc(b.tip)}" />`;
      }).join("");
    }

    // The legend: each entry's line key (solid, dashed, dotted or the reference style; none with
    // `noLine`) and marker shape beside its name, so a series is never told by color alone.
    function svgLegend(items) {
      return `<div class="legend">${items.map(it => {
        const line = it.noLine ? "" : `<line class="key ${escAttr(it.cls)}${it.dashed ? " dashed" : ""}${it.dotted ? " dotted" : ""}" x1="0" y1="6" x2="26" y2="6" />`;
        let mark = "";
        if (it.shape === "square") mark = `<rect class="${escAttr(it.cls)} fill" x="9" y="2" width="8" height="8" />`;
        if (it.shape === "circle") mark = `<circle class="${escAttr(it.cls)} fill" cx="13" cy="6" r="4" />`;
        if (it.shape === "small") mark = `<circle class="${escAttr(it.cls)} fill" cx="13" cy="6" r="2.5" />`;
        if (it.shape === "diamond") mark = `<path class="${escAttr(it.cls)} fill" d="M13 1L18 6L13 11L8 6Z" />`;
        if (it.shape === "area") mark = `<rect class="${escAttr(it.cls)} area" x="0" y="1" width="26" height="10" />`;
        return `<span class="legend-item"><svg viewBox="0 0 26 12" width="26" height="12" aria-hidden="true">${line}${mark}</svg>${esc(it.name)}</span>`;
      }).join("")}</div>`;
    }

    // A chart with its export buttons, legend and caption (the figure's last child). Its data table
    // is rendered next to it and linked from the svg (svgFrame's `details`).
    function chartFigure(spec) {
      return `<figure class="viz">${chartTools(spec.svg)}${spec.legend || ""}${spec.svg}<figcaption class="sub">${esc(spec.caption)}</figcaption></figure>`;
    }

    // A figure's two download buttons, named for its chart: the svg's title, which svgFrame writes
    // first and has already escaped.
    function chartTools(svg) {
      const m = /<title>([^<]*)<\/title>/.exec(String(svg || ""));
      const name = m && m[1] ? m[1] : "chart";
      return `<div class="chart-tools"><button type="button" class="tool" data-act="chart-svg" aria-label="SVG: ${name}">SVG</button>` +
        `<button type="button" class="tool" data-act="chart-png" aria-label="PNG: ${name}">PNG</button></div>`;
    }

    // The chart a figure holds as a standalone SVG document: `{text, w, h, title}`. The page's
    // colors are CSS tokens that do not leave the page, so every element of a copy is given its
    // computed style and loses its class; the legend is drawn above the chart, the figure's
    // background goes under both, and the hover targets are left out. The svg on the page is
    // not changed.
    function chartDocument(fig) {
      const props = ["fill", "fill-opacity", "stroke", "stroke-width", "stroke-dasharray", "stroke-opacity",
        "stroke-linecap", "stroke-linejoin", "opacity", "font-family", "font-size", "font-weight", "visibility"];
      const styled = el => {
        const copy = el.cloneNode(true);
        const from = [el, ...el.querySelectorAll("*")];
        const to = [copy, ...copy.querySelectorAll("*")];
        const drop = [];
        from.forEach((src, i) => {
          if (src.classList && src.classList.contains("hit")) drop.push(to[i]);
          const cs = getComputedStyle(src);
          to[i].setAttribute("style", props.map(p => `${p}:${cs.getPropertyValue(p)}`).join(";"));
          to[i].removeAttribute("class");
          to[i].removeAttribute("aria-details");
          to[i].removeAttribute("aria-hidden");
        });
        drop.forEach(d => d.remove());
        return copy;
      };
      const svg = fig.querySelector("svg.chart");
      // The SVG namespace, read from the page's own svg (the page holds no address).
      const NS = svg.namespaceURI;
      const box = String(svg.getAttribute("viewBox") || "").trim().split(/\s+/).map(Number);
      const w = box[2] > 0 ? box[2] : 540;
      const h = box[3] > 0 ? box[3] : 300;
      const titleEl = svg.querySelector("title");
      const title = titleEl ? titleEl.textContent : "";
      const legend = fig.querySelector(".legend");
      const items = legend ? [...legend.querySelectorAll(".legend-item")] : [];
      const lcs = legend ? getComputedStyle(legend) : null;
      const ctx = document.createElement("canvas").getContext("2d");
      if (ctx && lcs) ctx.font = `${lcs.fontWeight} ${lcs.fontSize} ${lcs.fontFamily}`;
      const lineH = 18;
      let x = 0;
      let y = 0;
      const placed = items.map(it => {
        const text = it.textContent.trim();
        const tw = ctx ? ctx.measureText(text).width : text.length * 7;
        const iw = 26 + 6 + tw + 16;
        if (x > 0 && x + iw > w) {
          x = 0;
          y += lineH;
        }
        const at = {it, text, x, y};
        x += iw;
        return at;
      });
      const top = placed.length ? y + lineH + 8 : 0;
      let bg = "";
      for (let el = fig; el && !bg; el = el.parentElement) {
        const c = getComputedStyle(el).backgroundColor;
        if (c && c !== "transparent" && !/^rgba\(.*,\s*0\)$/.test(c)) bg = c;
      }
      const root = document.createElementNS(NS, "svg");
      root.setAttribute("xmlns", NS);
      root.setAttribute("viewBox", `0 0 ${w} ${h + top}`);
      root.setAttribute("width", String(w));
      root.setAttribute("height", String(h + top));
      const t = document.createElementNS(NS, "title");
      t.textContent = title;
      root.appendChild(t);
      const rect = document.createElementNS(NS, "rect");
      rect.setAttribute("width", "100%");
      rect.setAttribute("height", "100%");
      rect.setAttribute("fill", bg || "#ffffff");
      root.appendChild(rect);
      placed.forEach(p => {
        const key = p.it.querySelector("svg");
        if (key) {
          const k = styled(key);
          k.setAttribute("x", String(p.x));
          k.setAttribute("y", String(p.y + 3));
          root.appendChild(k);
        }
        const label = document.createElementNS(NS, "text");
        label.setAttribute("x", String(p.x + 32));
        label.setAttribute("y", String(p.y + 13));
        label.setAttribute("style", `fill:${lcs.color};font-family:${lcs.fontFamily};font-size:${lcs.fontSize};font-weight:${lcs.fontWeight}`);
        label.textContent = p.text;
        root.appendChild(label);
      });
      const chart = styled(svg);
      chart.setAttribute("x", "0");
      chart.setAttribute("y", String(top));
      chart.setAttribute("width", String(w));
      chart.setAttribute("height", String(h));
      root.appendChild(chart);
      const text = '<?xml version="1.0" encoding="UTF-8"?>\n' + new XMLSerializer().serializeToString(root) + "\n";
      return {text, w, h: h + top, title};
    }

    // Downloads the chart of the figure holding `button`: the document above, or a PNG of it drawn
    // at twice its size.
    function exportChart(button, kind) {
      const fig = button.closest("figure.viz");
      if (!fig || !fig.querySelector("svg.chart")) return;
      const doc = chartDocument(fig);
      const base = fileSafe(doc.title || "chart");
      if (kind === "svg") {
        downloadText(base + ".svg", doc.text, "image/svg+xml");
        return;
      }
      const url = URL.createObjectURL(new Blob([doc.text], {type: "image/svg+xml"}));
      const img = new Image();
      img.onload = () => {
        const canvas = document.createElement("canvas");
        canvas.width = Math.round(doc.w * 2);
        canvas.height = Math.round(doc.h * 2);
        const g = canvas.getContext("2d");
        g.scale(2, 2);
        g.drawImage(img, 0, 0, doc.w, doc.h);
        URL.revokeObjectURL(url);
        canvas.toBlob(blob => {
          if (blob) downloadBlob(base + ".png", blob);
        }, "image/png");
      };
      img.onerror = () => URL.revokeObjectURL(url);
      img.src = url;
    }

