"""Interactive-plot HTML assembly (uPlot, vendored) — two delivery shapes.

:func:`build_plot_html` turns a plain ``PlotSpec`` dict (arrays, words and
marks, ignorant of job/RunRef internals) into one offline HTML file with uPlot
and the data inlined — no CDN, no network, no templating library.
``plot_waveform`` writes it to disk and opens it on the desktop (terminal
clients).

:func:`build_widget_html` builds the *generic* MCP Apps renderer template
(SEP-1865): uPlot + the vendored ext-apps ``App`` runtime inlined, NO data baked
in. It is served once as the stable ``ui://`` resource the tool references; the
host renders it in a sandboxed iframe and pipes the per-call chart spec in via
``app.ontoolresult``. Both shapes share the same :data:`_RENDER_JS` core.

Every colour, size and font comes from :mod:`ltspice_mcp.lib.chart_style`,
inlined at import as CSS variables and constants; a series carries a role,
which the core maps to the current theme's colour, so the widget follows a
theme change without a new spec. Every word and number a reader sees, except
the tick labels (recomputed on zoom by :data:`TICK_JS`, which the tests pin to
the Python rule), arrives in the spec already formatted.

Security: signal/node names flow into the page. For the file, chart data + labels
are emitted as a single JSON blob in a ``<script type="application/json">``
element (``</`` neutralized so a crafted name cannot close the script early) and
the title and subtitle in the markup are ``html.escape``-d. The core sets every
text from the spec with ``textContent``. The widget template is a static literal
with NO user data interpolated at all — the per-call spec arrives at runtime via
the host bridge, never as markup.
"""

import html
import json
import re
from functools import lru_cache
from importlib.resources import files
from typing import Any

from ltspice_mcp.lib import chart_style as cs
from ltspice_mcp.lib.format import SI_PREFIXES

_ASSET_PKG = "ltspice_mcp"

# MIME type SEP-1865 mandates for an HTML UI resource — how an apps-capable host
# knows to render the resource as an interactive iframe, not show its source.
WIDGET_MIME_TYPE = "text/html;profile=mcp-app"

# Stable, predeclared ``ui://`` URI for the one generic plot renderer. The tool
# references it via ``_meta.ui.resourceUri``; the host fetches it with
# ``resources/read``. One renderer serves every plot — the per-call data is piped
# in at runtime, so the URI never changes (it stays prefetchable/cacheable).
WIDGET_RESOURCE_URI = "ui://ltspice-mcp/plot"

# Namespaced key under the tool result's ``_meta`` carrying the per-call chart
# spec (a JSON string) for the widget. ``_meta`` is not shown to the model, so the
# chart data never reaches it (the model reads the reply's trace summaries); the
# widget reads this in ``app.ontoolresult``.
WIDGET_SPEC_META_KEY = "ltspice/plotSpec"


@lru_cache(maxsize=1)
def _uplot_js() -> str:
    return (files(_ASSET_PKG) / "assets" / "uplot" / "uPlot.iife.min.js").read_text("utf-8")


@lru_cache(maxsize=1)
def _uplot_css() -> str:
    return (files(_ASSET_PKG) / "assets" / "uplot" / "uPlot.min.css").read_text("utf-8")


# ---------------------------------------------------------------------------
# Styles, from the tokens
# ---------------------------------------------------------------------------

#: Host style variables (ext-apps) the widget adopts when the host sends them.
_HOST_VARIABLES = {
    "surface": "--color-background-primary",
    "ink": "--color-text-primary",
    "ink2": "--color-text-secondary",
}


def _theme_variables(theme: str, *, host: bool) -> str:
    """The CSS custom properties of ``theme``: one per token, the scales as
    ``--c0``…, ``--b0``…, ``--s0``…; with ``host``, the surface and inks take
    the host's style variables first."""
    tokens = cs.THEMES[theme]
    out: list[str] = []
    for name in ("surface", "ink", "ink2", "grid", "grid_minor", "axis", "ref"):
        value = tokens[name]
        if host and name in _HOST_VARIABLES:
            value = f"var({_HOST_VARIABLES[name]}, {value})"
        out.append(f"--{name.replace('_', '-')}:{value}")
    for prefix, scale in (("c", "categorical"), ("b", "blue"), ("s", "spectrum")):
        out += [f"--{prefix}{i}:{color}" for i, color in enumerate(tokens[scale])]
    out.append(f"--band:{tokens['band_opacity']}")
    out.append(f"color-scheme:{theme}")
    return ";".join(out)


_SIZE = cs.SIZE

# Layout shared by the file and the widget. ``.chart`` is the root renderSpec
# draws into; the legend is a table, the tooltip a fixed box.
_LAYOUT_CSS = (
    "body{margin:16px;background:var(--surface);color:var(--ink);"
    f"font-size:{_SIZE['legend']:g}px}}"
    f"h1{{font-size:{_SIZE['title']:g}px;font-weight:600;margin:0}}"
    f".sub{{color:var(--ink2);font-size:{_SIZE['subtitle']:g}px;margin:2px 0 0}}"
    ".chart{margin-top:10px}.chart.side{display:flex;align-items:flex-start;gap:16px}"
    f".ylab{{color:var(--ink2);font-size:{_SIZE['axis_title']:g}px;font-weight:500;"
    "margin:8px 0 2px;font-variant-numeric:tabular-nums}"
    f".xlab{{color:var(--ink2);font-size:{_SIZE['axis_title']:g}px;font-weight:500;"
    "text-align:right;margin:0 0 4px}"
    ".legend{border-collapse:collapse;margin-top:10px;font-variant-numeric:tabular-nums}"
    ".legend td,.legend th{padding:2px 14px 2px 0;text-align:left;vertical-align:middle}"
    f".legend th{{color:var(--ink2);font-size:{_SIZE['legend_head']:g}px;font-weight:500}}"
    ".legend tr.row{cursor:pointer}.legend tr.off{opacity:.4;text-decoration:line-through}"
    ".key{display:inline-block;width:22px;height:0;vertical-align:middle;"
    f"border-top:{_SIZE['line']:g}px solid}}"
    ".tip{position:fixed;pointer-events:none;display:none;z-index:9;"
    "background:var(--surface);color:var(--ink);border:1px solid var(--axis);"
    f"padding:4px 6px;font-size:{_SIZE['tick']:g}px;font-variant-numeric:tabular-nums}}"
    ".tip div{white-space:nowrap}.tip .key{width:14px;margin-right:6px}"
    ".tip .head{color:var(--ink2)}"
    ".legend td.keys{width:1%;white-space:nowrap}"
    ".legend .keys .key+.key{margin-left:4px}.legend .src{margin-right:14px}"
    ".legend .src .key{margin-right:6px}.legend td.heading{color:var(--ink2);font-weight:500}"
)

# The file follows the reader's colour scheme.
_FILE_CSS = (
    f":root{{{_theme_variables('light', host=False)}}}"
    "@media (prefers-color-scheme: dark){"
    f":root{{{_theme_variables('dark', host=False)}}}}}"
    f"body{{font-family:{cs.FONT_HTML}}}" + _LAYOUT_CSS
)

# The widget follows the host's theme (a ``dark`` class on the root) and adopts
# the host's background, text colours and font where the host sends them.
_WIDGET_CSS = (
    f":root{{{_theme_variables('light', host=True)}}}"
    f"html.dark{{{_theme_variables('dark', host=True)}}}"
    f"body{{font-family:var(--font-sans, {cs.FONT_HTML})}}"
    "#status{color:var(--ink2);font-size:12px;margin:0 0 8px}" + _LAYOUT_CSS
)

# ---------------------------------------------------------------------------
# Ticks (the same rule as chart_style; tests run both over one vector file)
# ---------------------------------------------------------------------------

#: The tick functions of the JS core, free of the DOM so ``node`` can run them:
#: ``linearTicks``, ``dbTicks``, ``degreeTicks``, ``logTicks``,
#: ``logMinorTicks``, ``tickLabels(ticks, unit)`` -> ``{labels, prefix}`` and
#: ``logLabel``, each the port of its ``chart_style`` namesake.
TICK_JS = """
var PREFIX = __PREFIXES__;
var MINUS = '\\u2212';
function siPrefix(m) {
  for (var i = 0; i < PREFIX.length; i++) if (m >= PREFIX[i][0] * (1 - 1e-9)) return PREFIX[i];
  return PREFIX[PREFIX.length - 1];
}
function signed(t) {
  if (t.charAt(0) === '-') { var b = t.slice(1); return /[1-9]/.test(b) ? MINUS + b : b; }
  return t;
}
function linearTicks(lo, hi, target) {
  target = target || 5;
  var span = hi - lo;
  if (!(span > 0)) return [lo];
  var raw = span / target, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  var ms = [1, 2, 2.5, 5, 10], step = 10 * mag;
  for (var i = 0; i < ms.length; i++) if (raw <= ms[i] * mag * (1 + 1e-9)) { step = ms[i] * mag; break; }
  return stepTicks(lo, hi, step);
}
function stepTicks(lo, hi, step) {
  var first = Math.ceil(lo / step - 1e-9), last = Math.floor(hi / step + 1e-9), out = [];
  for (var k = first; k <= last; k++) out.push(k === 0 ? 0 : k * step);
  return out;
}
function multipleTicks(lo, hi, base, factors) {
  var step = base * factors[factors.length - 1];
  for (var i = 0; i < factors.length; i++) if ((hi - lo) / (base * factors[i]) <= 8) { step = base * factors[i]; break; }
  return stepTicks(lo, hi, step);
}
function dbTicks(lo, hi) { return multipleTicks(lo, hi, hi - lo < 60 ? 10 : 20, [1, 2, 5, 10, 20, 50]); }
function degreeTicks(lo, hi) { return multipleTicks(lo, hi, hi - lo < 90 ? 15 : 45, [1, 2, 4, 8, 16, 32]); }
function tickLabels(ticks, unit) {
  var top = 0, i, d;
  for (i = 0; i < ticks.length; i++) top = Math.max(top, Math.abs(ticks[i]));
  if (!top) return { labels: ticks.map(function () { return '0'; }), prefix: '' };
  var p = siPrefix(top), scale = p[0], step = Infinity;
  for (i = 1; i < ticks.length; i++) if (ticks[i] !== ticks[i - 1]) step = Math.min(step, Math.abs(ticks[i] - ticks[i - 1]));
  if (!isFinite(step)) step = top;
  var dec = 6;
  for (d = 0; d < 7; d++) {
    var exact = ticks.every(function (t) {
      return Math.abs(Number((t / scale).toFixed(d)) * scale - t) <= 1e-9 * Math.max(Math.abs(t), step);
    });
    if (exact) { dec = d; break; }
  }
  var suffix = unit ? '' : p[1];
  return {
    labels: ticks.map(function (t) { return signed((t / scale).toFixed(dec)) + (t ? suffix : ''); }),
    prefix: p[1],
  };
}
function logTicks(lo, hi) {
  var first = Math.ceil(Math.log10(lo) - 1e-9), last = Math.floor(Math.log10(hi) + 1e-9), out = [], k;
  if (hi / lo >= 100 * (1 - 1e-9)) { for (k = first; k <= last; k++) out.push(Math.pow(10, k)); return out; }
  for (k = first - 1; k <= last; k++) [1, 2, 5].forEach(function (m) {
    var v = m * Math.pow(10, k);
    if (lo * (1 - 1e-9) <= v && v <= hi * (1 + 1e-9)) out.push(v);
  });
  return out.sort(function (a, b) { return a - b; });
}
function logMinorTicks(lo, hi) {
  var out = [];
  for (var k = Math.floor(Math.log10(lo)); k <= Math.ceil(Math.log10(hi)); k++)
    for (var m = 2; m < 10; m++) { var v = m * Math.pow(10, k); if (lo <= v && v <= hi) out.push(v); }
  return out;
}
function logLabel(v) {
  if (v === 0) return '0';
  if (v == null || !isFinite(v)) return '';
  var p = siPrefix(Math.abs(v));
  return signed(String(Number((v / p[0]).toPrecision(6)))) + p[1];
}
function axisTitle(name, unit, prefix) { return unit ? name + ' (' + prefix + unit + ')' : name; }
""".replace("__PREFIXES__", json.dumps([list(p) for p in SI_PREFIXES]))

# ---------------------------------------------------------------------------
# The render core
# ---------------------------------------------------------------------------

# Shared render core — NO user data is interpolated (the tokens are constants,
# placed once at import). Defines renderSpec(spec, root), which draws one uPlot
# per panel, stacked, with the y title above each panel, the x ticks and title
# under the last, then the legend table; it returns {refresh, dispose}:
# refresh() redraws in the current theme, dispose() tears the charts down. A
# panel's data is one or more tables ``[x, y...]``: series that share an axis
# share a table, and a .step overlay whose steps have their own time vectors
# has one per step, which uPlot.join aligns — joining each line across the
# other tables' samples and breaking it only at its own nulls. The panels share
# one synced x cursor.
_RENDER_JS = (
    TICK_JS
    + """
var SIZE = __SIZE__, MANY_OPACITY = __MANY__, DIMMED = __DIMMED__, FIRST = __FIRST__;
var renderCount = 0;
function renderSpec(spec, root) {
  var syncKey = 'plot' + (++renderCount);
  var charts = [], hidden = {}, active = null;
  var dpr = function () { return uPlot.pxRatio || window.devicePixelRatio || 1; };
  var styles = getComputedStyle(document.documentElement);
  function tok(name) { return styles.getPropertyValue('--' + name).trim(); }
  function surface() { return getComputedStyle(document.body).backgroundColor || tok('surface'); }
  function font(size, weight) {
    return (weight || '') + ' ' + (size * dpr()) + 'px ' + getComputedStyle(document.body).fontFamily;
  }
  function roleColor(role) {
    var s = role && role.scale, k = role ? role.step : 4;
    var name = s === 'blue' ? 'b' + k : s === 'spectrum' ? 's' + k : 'c' + k;
    return tok(name);
  }
  function rgba(color, alpha) {
    var m = /^#([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(color);
    if (!m || alpha >= 1) return color;
    return 'rgba(' + parseInt(m[1], 16) + ',' + parseInt(m[2], 16) + ',' + parseInt(m[3], 16) + ',' + alpha + ')';
  }
  // The first of two sources is drawn dashed, thinner and faded, under the second.
  function isFirst(role) { return !!(role && role.first_source); }
  function strokeOf(role) {
    var alpha = (role && role.scale === 'many' ? MANY_OPACITY : 1) * (isFirst(role) ? FIRST.opacity : 1);
    return rgba(roleColor(role), alpha);
  }
  function widthOf(role) { return isFirst(role) ? FIRST.width : SIZE.line; }
  function fmt(v, unit, kind) {
    if (v == null || !isFinite(v)) return '\\u2014';
    if (kind === 'db' || kind === 'deg') return signed(v.toFixed(2)) + ' ' + unit;
    if (v === 0) return '0' + (unit ? ' ' + unit : '');
    var p = siPrefix(Math.abs(v));
    var t = signed(String(Number((v / p[0]).toPrecision(4))));
    return unit ? t + ' ' + p[1] + unit : t + p[1];
  }
  var logx = spec.x.scale === 'log';
  var panels = spec.panels, legend = spec.legend || { rows: [] };
  // The legend goes in a right-hand column only when it has no value columns
  // and every label fits in 30 % of the width.
  var measure = document.createElement('canvas').getContext('2d');
  measure.font = SIZE.legend + 'px ' + getComputedStyle(document.body).fontFamily;
  function sideLegend(w) {
    if ((legend.columns || []).length || !legend.rows.length) return false;
    var keyed = legend.sources ? 66 : 40;
    for (var i = 0; i < legend.rows.length; i++) {
      var text = legend.rows[i].label || legend.rows[i].heading || '';
      if (measure.measureText(text).width + keyed > w * SIZE.legend_column) return false;
    }
    return true;
  }
  var box = document.createElement('div');
  box.className = 'chart';
  root.appendChild(box);
  var plots = document.createElement('div');
  box.appendChild(plots);
  function widths() {
    var w = Math.max(240, root.clientWidth || (window.innerWidth - 2 * SIZE.gutter));
    var side = sideLegend(w);
    box.classList.toggle('side', side);
    return side ? Math.floor(w * (1 - SIZE.legend_column)) - SIZE.gutter : w;
  }
  var W = widths();
  var H = __HEIGHTS__[Math.min(panels.length, 5)];
  // Each spec series' index in the whole chart, and the chart series it is.
  function seriesSlots(panel) {
    var out = {};
    for (var k = 0; k < panel.series.length; k++) out[panel.series[k].index] = k + 1;
    return out;
  }
  function markYs(panel) {
    var out = [];
    (panel.marks || []).forEach(function (m) {
      ['y', 'y0', 'y1'].forEach(function (k) {
        if (m[k] != null && (m.type !== 'ref' || m.axis === 'y')) out.push(m[k]);
      });
    });
    return out;
  }
  function yRange(panel) {
    var extra = markYs(panel);
    return function (u, lo, hi) {
      extra.forEach(function (v) { lo = lo == null ? v : Math.min(lo, v); hi = hi == null ? v : Math.max(hi, v); });
      if (lo == null) return [0, 1];
      if (hi === lo) { var d = Math.abs(lo) * 0.05 || 1; return [lo - d, hi + d]; }
      var pad = (hi - lo) * 0.05;
      return [lo - pad, hi + pad];
    };
  }
  function ySplits(panel) {
    var kind = panel.y.kind;
    return function (u, i, lo, hi) {
      if (kind === 'db') return dbTicks(lo, hi);
      if (kind === 'deg') return degreeTicks(lo, hi);
      return linearTicks(lo, hi, H >= 230 ? 5 : 4);
    };
  }
  function xSplits(u, i, lo, hi) { return logx ? logTicks(lo, hi) : linearTicks(lo, hi, 6); }
  // Text with a surface-coloured halo, so a line under it does not cut it.
  function halo(ctx, text, x, y, fill) {
    ctx.lineJoin = 'round';
    ctx.lineWidth = SIZE.halo * dpr();
    ctx.strokeStyle = surface();
    ctx.strokeText(text, x, y);
    ctx.fillStyle = fill;
    ctx.fillText(text, x, y);
  }
  // Place a label at the first spot whose box stays in the plot and clears
  // every label placed before it in this panel; draw nothing when none does.
  function place(u, ctx, placed, spots, text, size) {
    var d = dpr(), b = u.bbox, w = ctx.measureText(text).width, h = size * d;
    for (var i = 0; i < spots.length; i++) {
      var x = spots[i][0], y = spots[i][1], a = spots[i][2];
      var x0 = a === 'end' ? x - w : a === 'middle' ? x - w / 2 : x;
      var r = [x0 - 2 * d, y - h, x0 + w + 2 * d, y + 3 * d];
      if (r[0] < b.left || r[2] > b.left + b.width || r[1] < b.top || r[3] > b.top + b.height) continue;
      if (placed.some(function (q) { return r[0] < q[2] && q[0] < r[2] && r[1] < q[3] && q[1] < r[3]; })) continue;
      if (spots[i][3] && nearTrace(u, r)) continue;
      placed.push(r);
      ctx.textAlign = a === 'end' ? 'right' : a === 'middle' ? 'center' : 'left';
      return [x, y];
    }
    return null;
  }
  // Whether a visible trace passes within the label's box (with 10 px to spare
  // around a reference-line label).
  function nearTrace(u, r) {
    var d = dpr(), pad = 10 * d;
    for (var s = 1; s < u.series.length; s++) {
      if (!u.series[s].show) continue;
      for (var px = r[0]; px <= r[2]; px += 4 * d) {
        var i = u.posToIdx(px / d - u.bbox.left / d);
        var v = u.data[s][i];
        if (v == null) continue;
        var py = u.valToPos(v, 'y', true);
        if (py > r[1] - pad && py < r[3] + pad) return true;
      }
    }
    return false;
  }
  function marksPlugin(panel, first) {
    var slots = seriesSlots(panel);
    function shown(u, m) { var k = slots[m.series]; return k == null || u.series[k].show; }
    return { hooks: {
      drawClear: function (u) {
        var ctx = u.ctx, b = u.bbox, d = dpr();
        ctx.save();
        if (logx) {  // minor decades, unlabelled
          ctx.strokeStyle = tok('grid-minor');
          ctx.lineWidth = d;
          logMinorTicks(u.scales.x.min, u.scales.x.max).forEach(function (v) {
            var x = Math.round(u.valToPos(v, 'x', true)) + 0.5;
            ctx.beginPath(); ctx.moveTo(x, b.top); ctx.lineTo(x, b.top + b.height); ctx.stroke();
          });
        }
        (panel.marks || []).forEach(function (m) {
          if (m.type !== 'band' || !shown(u, m)) return;
          var x0 = Math.max(b.left, u.valToPos(m.x0, 'x', true));
          var x1 = Math.min(b.left + b.width, u.valToPos(m.x1, 'x', true));
          var ya = u.valToPos(m.y1, 'y', true), yb = u.valToPos(m.y0, 'y', true);
          ctx.globalAlpha = parseFloat(tok('band')) || 0.1;
          ctx.fillStyle = roleColor(m.role);
          ctx.fillRect(x0, ya, x1 - x0, yb - ya);
        });
        ctx.restore();
      },
      draw: function (u) {
        var ctx = u.ctx, b = u.bbox, d = dpr(), placed = [];
        var L = b.left, R = b.left + b.width, T = b.top, B = b.top + b.height;
        ctx.save();
        ctx.textBaseline = 'alphabetic';
        function line(x0, y0, x1, y1, color, width) {
          ctx.strokeStyle = color; ctx.lineWidth = width * d;
          ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
        }
        var marks = panel.marks || [];
        // Reference lines and the settling dimension under the dots.
        marks.forEach(function (m) {
          if (m.type === 'ref' && m.axis === 'y') {
            var y = Math.round(u.valToPos(m.y, 'y', true)) + 0.5;
            line(L, y, R, y, tok('ref'), 1);
          } else if (m.type === 'ref') {
            var x = Math.round(u.valToPos(m.x, 'x', true)) + 0.5;
            if (x >= L && x <= R && shown(u, m)) line(x, T, x, B, tok('ref'), 1);
          } else if (m.type === 'bar' && shown(u, m)) {
            var bx = u.valToPos(m.x, 'x', true);
            line(bx, u.valToPos(m.y0, 'y', true), bx, u.valToPos(m.y1, 'y', true), roleColor(m.role), widthOf(m.role));
          } else if (m.type === 'dim' && shown(u, m)) {
            var a = u.valToPos(m.x0, 'x', true), c = u.valToPos(m.x1, 'x', true), yy = T + 16 * d;
            line(a, yy, c, yy, tok('ink2'), 1);
            line(a, yy - 4 * d, a, yy + 4 * d, tok('ink2'), 1);
            line(c, yy - 4 * d, c, yy + 4 * d, tok('ink2'), 1);
          }
        });
        marks.forEach(function (m) {
          if (m.type !== 'dot' || !shown(u, m)) return;
          var x = u.valToPos(m.x, 'x', true), y = u.valToPos(m.y, 'y', true);
          ctx.beginPath(); ctx.arc(x, y, SIZE.dot_r * d, 0, 2 * Math.PI);
          if (isFirst(m.role)) {
            // The first of two sources: a hollow dot, ringed in its colour.
            ctx.fillStyle = surface(); ctx.fill();
            ctx.lineWidth = FIRST.width * d; ctx.strokeStyle = roleColor(m.role); ctx.stroke();
          } else {
            ctx.fillStyle = roleColor(m.role); ctx.fill();
            ctx.lineWidth = SIZE.dot_ring * d; ctx.strokeStyle = surface(); ctx.stroke();
          }
        });
        // Labels last, each where it clears the others.
        marks.forEach(function (m) {
          if (!m.label || (m.type !== 'ref' && !shown(u, m))) return;
          var spot, size = m.type === 'ref' ? SIZE.ref_label : SIZE.mark_label;
          ctx.font = font(size);
          var fill = m.type === 'dot' || m.type === 'dim' ? tok('ink') : tok('ink2');
          if (m.type === 'ref' && m.axis === 'y') {
            var y = u.valToPos(m.y, 'y', true), e = 6 * d;
            spot = place(u, ctx, placed, [
              [L + e, y - 5 * d, 'start', 1], [R - e, y - 5 * d, 'end', 1],
              [L + e, y + 13 * d, 'start', 1], [R - e, y + 13 * d, 'end', 1],
              [L + e, y - 18 * d, 'start', 1], [R - e, y - 18 * d, 'end', 1]], m.label, size);
          } else if (m.type === 'dot') {
            var px = u.valToPos(m.x, 'x', true), py = u.valToPos(m.y, 'y', true), g = 10 * d;
            spot = place(u, ctx, placed, [
              [px + g, py + 4 * d, 'start', 1], [px + g, py + 18 * d, 'start', 1],
              [px - g, py + 4 * d, 'end', 1], [px - g, py + 18 * d, 'end', 1],
              [px, py + 22 * d, 'middle', 1], [px, py - 12 * d, 'middle', 1]], m.label, size);
          } else if (m.type === 'level') {
            var ly = u.valToPos(m.y, 'y', true);
            spot = place(u, ctx, placed, m.at === 'end'
              ? [[R - 6 * d, ly - 6 * d, 'end'], [R - 6 * d, ly + 15 * d, 'end']]
              : [[L + 6 * d, ly - 6 * d, 'start'], [L + 6 * d, ly + 15 * d, 'start']], m.label, size);
          } else if (m.type === 'dim') {
            var a = u.valToPos(m.x0, 'x', true), c = u.valToPos(m.x1, 'x', true), yy = T + 16 * d;
            spot = place(u, ctx, placed, [
              [(a + c) / 2, yy - 5 * d, 'middle', 1], [c + 8 * d, yy + 4 * d, 'start', 1],
              [a - 8 * d, yy + 4 * d, 'end', 1], [a, yy + 18 * d, 'start', 1]], m.label, size);
          }
          if (spot) halo(ctx, m.label, spot[0], spot[1], fill);
        });
        // Corner markers: a short tick on the first panel's top edge and a
        // quiet label under it.
        if (first) (spec.annotations || []).forEach(function (an) {
          var x = u.valToPos(an.x, 'x', true);
          if (x < L || x > R) return;
          line(x, T, x, T + 6 * d, tok('ink2'), 1);
          ctx.font = font(SIZE.ref_label);
          var spots = [];
          for (var k = 0; k < 6; k++) spots.push([x, T + (18 + 13 * k) * d, 'middle', 1]);
          spots = spots.concat(spots.map(function (s) { return [s[0], s[1], s[2]]; }));
          var spot = place(u, ctx, placed, spots, an.label || '', SIZE.ref_label);
          if (spot) halo(ctx, an.label || '', spot[0], spot[1], tok('ink2'));
        });
        ctx.restore();
      },
    } };
  }
  // One tooltip for the chart: the x value, then every visible series' value
  // at it, keyed by a short line in the series' style; for a chart drawn in
  // one faded colour, the series nearest the cursor.
  var tip = document.createElement('div');
  tip.className = 'tip';
  document.body.appendChild(tip);
  // A key in a line's style: a dashed key is drawn as a gradient, which
  // gives the dash its lengths, where a dashed border would not.
  function paintKey(k, role, color) {
    var c = color ? rgba(color, isFirst(role) ? FIRST.opacity : 1) : strokeOf(role);
    if (isFirst(role)) {
      k.style.borderTop = '0';
      k.style.height = FIRST.width + 'px';
      k.style.background = 'repeating-linear-gradient(90deg,' + c + ' 0 ' + FIRST.dash[0] +
        'px,transparent ' + FIRST.dash[0] + 'px ' + (FIRST.dash[0] + FIRST.dash[1]) + 'px)';
    } else {
      k.style.borderTopColor = c;
    }
  }
  function keyOf(role) {
    var k = document.createElement('span');
    k.className = 'key';
    paintKey(k, role);
    return k;
  }
  function tipPlugin(panel) {
    return { hooks: { setCursor: function (u) {
      if (active !== u) return;
      var i = u.cursor.idx;
      if (i == null || u.cursor.left < 0) { tip.style.display = 'none'; return; }
      tip.textContent = '';
      var head = document.createElement('div');
      head.className = 'head';
      head.textContent = fmt(u.data[0][i], spec.x.unit);
      tip.appendChild(head);
      var rows = [];
      for (var s = 1; s < u.series.length; s++) {
        if (!u.series[s].show || u.data[s][i] == null) continue;
        rows.push(s);
      }
      if (spec.palette === 'many' && rows.length) {
        var y = u.posToVal(u.cursor.top, 'y'), best = rows[0];
        rows.forEach(function (s) { if (Math.abs(u.data[s][i] - y) < Math.abs(u.data[best][i] - y)) best = s; });
        rows = [best];
      }
      rows.slice(0, 16).forEach(function (s) {
        var ser = panel.series[s - 1], r = document.createElement('div');
        r.appendChild(keyOf(ser.role));
        r.appendChild(document.createTextNode(fmt(u.data[s][i], panel.y.unit, panel.y.kind) + '  ' + ser.label));
        tip.appendChild(r);
      });
      if (rows.length > 16) {
        var more = document.createElement('div');
        more.className = 'head';
        more.textContent = '+' + (rows.length - 16);
        tip.appendChild(more);
      }
      var b = u.over.getBoundingClientRect();
      tip.style.display = 'block';
      var left = b.left + u.cursor.left + 14;
      if (left + tip.offsetWidth > window.innerWidth - 4) left = b.left + u.cursor.left - tip.offsetWidth - 14;
      tip.style.left = Math.max(4, left) + 'px';
      tip.style.top = (b.top + u.cursor.top + 14) + 'px';
    } } };
  }
  function axisStyle() {
    return {
      stroke: function () { return tok('ink2'); },
      grid: { stroke: function () { return tok('grid'); }, width: 1 },
      ticks: { show: false },
      font: SIZE.tick + 'px ' + getComputedStyle(document.body).fontFamily,
    };
  }
  var xlab = document.createElement('div');
  xlab.className = 'xlab';
  function alignX(u) {
    var area = u.over.getBoundingClientRect(), left = plots.getBoundingClientRect().left;
    xlab.style.width = Math.max(0, Math.round(area.right - left)) + 'px';
  }
  panels.forEach(function (panel, q) {
    var last = q === panels.length - 1;
    var ylab = document.createElement('div');
    ylab.className = 'ylab';
    ylab.textContent = axisTitle(panel.y.name || '', panel.y.unit, '');
    plots.appendChild(ylab);
    var series = [{}];
    panel.series.forEach(function (s) {
      var line = { label: s.label, width: widthOf(s.role), points: { show: false },
        stroke: function () { return strokeOf(s.role); } };
      if (isFirst(s.role)) line.dash = FIRST.dash;
      series.push(line);
    });
    var xAxis = axisStyle(), yAxis = axisStyle();
    xAxis.splits = xSplits;
    xAxis.size = last ? 28 : 6;
    xAxis.values = function (u, splits) {
      if (!last) return splits.map(function () { return ''; });
      var labels;
      if (logx) { labels = splits.map(logLabel); xlab.textContent = axisTitle(spec.x.name, spec.x.unit, ''); }
      else {
        var t = tickLabels(splits, spec.x.unit);
        labels = t.labels;
        xlab.textContent = axisTitle(spec.x.name, spec.x.unit, spec.x.unit ? t.prefix : '');
      }
      if (u.width < 560) labels = labels.map(function (l, k) { return k % 2 ? '' : l; });
      return labels;
    };
    yAxis.splits = ySplits(panel);
    yAxis.size = SIZE.tick_column + SIZE.tick_gap;
    yAxis.gap = SIZE.tick_gap;
    yAxis.values = function (u, splits) {
      var t = tickLabels(splits, panel.y.unit);
      ylab.textContent = axisTitle(panel.y.name || '', panel.y.unit, panel.y.unit ? t.prefix : '');
      return t.labels;
    };
    var opts = {
      width: W, height: H + (last ? 28 : 6),
      legend: { show: false },
      focus: { alpha: DIMMED },
      cursor: { sync: { key: syncKey, scales: ['x', null] }, points: { show: false }, focus: { prox: -1 } },
      scales: {
        x: logx ? { distr: 3, log: 10, time: false, range: function (u, lo, hi) { return [lo, hi]; } }
                : { time: false, range: function (u, lo, hi) { return [lo, hi]; } },
        y: { range: yRange(panel) },
      },
      axes: [xAxis, yAxis],
      series: series,
      plugins: [marksPlugin(panel, q === 0), tipPlugin(panel)],
    };
    // The x axis title ends where the plot area ends, not at the chart's
    // right padding.
    if (last) opts.hooks = { ready: [alignX], setSize: [alignX] };
    var holder = document.createElement('div');
    plots.appendChild(holder);
    var data = panel.tables.length === 1 ? panel.tables[0] : uPlot.join(panel.tables);
    var u = new uPlot(opts, data, holder);
    u._slots = seriesSlots(panel);
    u.over.addEventListener('mouseenter', function () { active = u; });
    u.over.addEventListener('mouseleave', function () { if (active === u) active = null; tip.style.display = 'none'; });
    charts.push(u);
  });
  plots.appendChild(xlab);
  // The legend: one row per colour group, a key in the series' style, the
  // label, then a cell per marked value. Hover raises the row's series; a
  // click hides or shows them.
  var table = document.createElement('table');
  table.className = 'legend';
  // Each key's painter, run again when the colour scheme changes.
  var keys = [];
  function addKey(cell, role, color) {
    var k = document.createElement('span');
    k.className = 'key';
    cell.appendChild(k);
    var paint = function () { paintKey(k, role, color ? tok(color) : null); };
    paint();
    keys.push(paint);
    return k;
  }
  var span = 2 + (legend.columns || []).length;
  if (legend.sources) {
    // The header of two sources: each one's line in the secondary ink, and its name.
    var top = table.insertRow().insertCell();
    top.colSpan = span;
    legend.sources.forEach(function (src) {
      var item = document.createElement('span');
      item.className = 'src';
      addKey(item, { first_source: !!src.first_source }, 'ink2');
      item.appendChild(document.createTextNode(src.label));
      top.appendChild(item);
    });
  }
  if ((legend.columns || []).length) {
    var head = table.insertRow();
    ['', ''].concat(legend.columns).forEach(function (text) {
      var th = document.createElement('th');
      th.textContent = text;
      head.appendChild(th);
    });
  }
  legend.rows.forEach(function (row) {
    var tr = table.insertRow();
    if (row.heading != null) {
      // A block of one source's points, where no point pairs.
      var h = tr.insertCell();
      h.colSpan = span;
      h.className = 'heading';
      h.textContent = row.heading;
      return;
    }
    tr.className = 'row';
    var cell = tr.insertCell();
    if (legend.sources) {
      // A stroke for each source the row draws, in its place: the first's, then the second's.
      cell.className = 'keys';
      [0, 1].forEach(function (source) {
        var role = {};
        for (var name in row.role) role[name] = row.role[name];
        if (source === 0) role.first_source = true;
        var k = addKey(cell, role);
        if ((row.sources || [1]).indexOf(source) < 0) k.style.visibility = 'hidden';
      });
    } else {
      addKey(cell, row.role);
    }
    tr.insertCell().textContent = row.label;
    (row.cells || []).forEach(function (text) { tr.insertCell().textContent = text; });
    var members = row.series || [];
    tr.addEventListener('mouseenter', function () {
      charts.forEach(function (u) {
        var k = u._slots[members[0]];
        if (k != null && members.length < u.series.length - 1) u.setSeries(k, { focus: true });
      });
    });
    tr.addEventListener('mouseleave', function () { charts.forEach(function (u) { u.setSeries(null, { focus: true }); }); });
    tr.addEventListener('click', function () {
      var off = !hidden[members[0]];
      members.forEach(function (m) { hidden[m] = off; });
      tr.classList.toggle('off', off);
      charts.forEach(function (u) {
        members.forEach(function (m) { var k = u._slots[m]; if (k != null) u.setSeries(k, { show: !off }); });
      });
    });
  });
  box.appendChild(table);
  function refresh() {
    styles = getComputedStyle(document.documentElement);
    keys.forEach(function (paint) { paint(); });
    charts.forEach(function (u) { u.redraw(false, true); });
  }
  function onResize() {
    var w = widths();
    charts.forEach(function (u, q) { u.setSize({ width: w, height: H + (q === charts.length - 1 ? 28 : 6) }); });
  }
  window.addEventListener('resize', onResize);
  var scheme = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;
  if (scheme && scheme.addEventListener) scheme.addEventListener('change', refresh);
  return {
    refresh: refresh,
    // destroy() also leaves the cursor sync group, so a re-render starts clean.
    dispose: function () {
      window.removeEventListener('resize', onResize);
      if (scheme && scheme.removeEventListener) scheme.removeEventListener('change', refresh);
      charts.forEach(function (u) { u.destroy(); });
      if (tip.parentNode) tip.parentNode.removeChild(tip);
    },
  };
}
""".replace("__SIZE__", json.dumps(cs.SIZE))
    .replace("__MANY__", json.dumps(cs.MANY_OPACITY))
    .replace("__DIMMED__", json.dumps(cs.DIMMED_OPACITY))
    .replace("__FIRST__", json.dumps(cs.FIRST_SOURCE))
    .replace("__HEIGHTS__", json.dumps([cs.panel_height(max(n, 1)) for n in range(6)]))
)

# Offline-file driver: reads the inlined JSON blob and renders once.
_FILE_INIT_JS = """
(function () {
  var spec = JSON.parse(document.getElementById('plot-data').textContent);
  renderSpec(spec, document.getElementById('panels'));
})();
"""


def build_plot_html(spec: dict[str, Any]) -> str:
    """Assemble a single self-contained HTML file from a PlotSpec.

    The page's ``<title>`` and heading are the spec's ``title``, its subtitle
    lines under it, both escaped. ``allow_nan=False``: non-finite samples must
    already be JSON ``null`` (the worker's job); a stray ``NaN`` raises here
    (fail loud) rather than emitting a ``NaN`` token the browser's
    ``JSON.parse`` would reject — which would silently blank the chart.
    """
    blob = json.dumps(spec, ensure_ascii=True, allow_nan=False).replace("</", "<\\/")
    esc_title = html.escape(str(spec.get("title") or ""))
    subtitle = "".join(
        f'<div class="sub">{html.escape(str(line))}</div>' for line in spec.get("subtitle") or ()
    )
    # Positional concatenation (not an f-string / .replace template): each piece
    # is inserted exactly once, so user text in the title or labels can never
    # introduce a placeholder that later expansion would substitute into.
    return "".join(
        [
            '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            "<title>",
            esc_title,
            "</title>\n<style>",
            _uplot_css(),
            "</style>\n",
            "<style>",
            _FILE_CSS,
            "</style>\n</head><body>\n",
            "<h1>",
            esc_title,
            "</h1>\n",
            subtitle,
            '\n<div id="panels"></div>\n',
            '<script id="plot-data" type="application/json">',
            blob,
            "</script>\n",
            "<script>",
            _uplot_js(),
            "</script>\n",
            "<script>",
            _RENDER_JS,
            _FILE_INIT_JS,
            "</script>\n</body></html>\n",
        ]
    )


def _globalize_ext_apps(bundle: str) -> str:
    """Rewrite the ext-apps ESM ``export{…}`` tail into a ``globalThis`` assign.

    The vendored ``app-with-deps`` bundle is minified ESM ending in
    ``export{a as App,…}``; an inline ``<script type="module">`` can't re-export,
    so turn the trailing export list into ``globalThis.ExtApps={App:a,…}``. Done
    with ``str`` slicing (not ``re.sub``) because the minified body is full of
    ``$`` sequences a regex replacement would mangle.
    """
    m = re.search(r"export\{([^}]+)\};?\s*$", bundle)
    if m is None:  # pragma: no cover - shape guard; vendored bundle always matches
        return bundle
    pairs = []
    for pair in m.group(1).split(","):
        names = [s.strip() for s in pair.split(" as ")]
        local = names[0]
        exported = names[1] if len(names) > 1 else local
        pairs.append(f"{exported}:{local}")
    return bundle[: m.start()] + "globalThis.ExtApps={" + ",".join(pairs) + "};"


@lru_cache(maxsize=1)
def _ext_apps_bundle() -> str:
    raw = (files(_ASSET_PKG) / "assets" / "ext-apps" / "app-with-deps.js").read_text("utf-8")
    return _globalize_ext_apps(raw)


# Widget driver — set ontoolresult BEFORE connect (the result can arrive
# immediately). ``ontoolresult`` receives the full CallToolResult; the chart spec
# rides in ``_meta["ltspice/plotSpec"]`` (a JSON string) — a non-model-visible
# channel, so the chart data never reaches the model. NO user data is in this
# template; the per-call spec arrives at runtime via the host bridge. The host
# context sets the theme (a ``dark`` class on the root) and, where the host sends
# them, its style variables and fonts.
_WIDGET_INIT_JS = """
(async function () {
  var X = globalThis.ExtApps, App = X.App;
  var root = document.getElementById('panels');
  var status = document.getElementById('status');
  var chart = null;
  function applyContext(ctx) {
    if (!ctx) return;
    if (ctx.theme) document.documentElement.classList.toggle('dark', ctx.theme === 'dark');
    var st = ctx.styles || {};
    if (st.variables && X.applyHostStyleVariables) X.applyHostStyleVariables(st.variables);
    if (st.css && st.css.fonts && X.applyHostFonts) X.applyHostFonts(st.css.fonts);
    if (chart) chart.refresh();
  }
  function draw(result) {
    var raw = result && result._meta && result._meta['__SPEC_KEY__'];
    if (!raw) { status.textContent = 'No plot data in this result.'; return; }
    var spec;
    try { spec = JSON.parse(raw); } catch (e) { status.textContent = 'Could not parse plot data.'; return; }
    status.style.display = 'none';
    if (chart) chart.dispose();
    document.getElementById('title').textContent = spec.title || '';
    var sub = document.getElementById('subtitle');
    sub.textContent = '';
    (spec.subtitle || []).forEach(function (line) {
      var d = document.createElement('div');
      d.className = 'sub';
      d.textContent = line;
      sub.appendChild(d);
    });
    root.textContent = '';
    chart = renderSpec(spec, root);
  }
  var app = new App({ name: 'ltspice-plot', version: '1.0.0' }, {});
  app.onhostcontextchanged = applyContext;
  app.ontoolresult = draw;
  await app.connect();
  applyContext(app.getHostContext ? app.getHostContext() : null);
})();
""".replace("__SPEC_KEY__", WIDGET_SPEC_META_KEY)


@lru_cache(maxsize=1)
def build_widget_html() -> str:
    """The generic MCP Apps renderer template (static; no per-call data).

    Inlines uPlot + the ext-apps ``App`` runtime; receives the chart spec at
    runtime via ``app.ontoolresult`` and renders it with the shared
    :data:`_RENDER_JS` core. Served as the stable ``ui://`` resource that the
    ``plot_waveform`` tool references via ``_meta.ui.resourceUri``. Cached: it
    never varies, so it is built once.
    """
    return "".join(
        [
            '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            "<title>LTspice plot</title>\n<style>",
            _uplot_css(),
            "</style>\n<style>",
            _WIDGET_CSS,
            "</style>\n</head><body>\n",
            '<div id="status">Waiting for plot data…</div>\n',
            '<h1 id="title"></h1><div id="subtitle"></div>\n',
            '<div id="panels"></div>\n',
            "<script>",
            _uplot_js(),
            "</script>\n",
            '<script type="module">\n',
            _ext_apps_bundle(),
            "\n",
            _RENDER_JS,
            _WIDGET_INIT_JS,
            "</script>\n</body></html>\n",
        ]
    )
