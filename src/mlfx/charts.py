"""Interaktivní grafy pro velké řady: TradingView Lightweight Charts (canvas, plynulé i pro
stovky tisíc svíček) a Plotly pro křivky učení.

``price_chart_html`` vrací samostatný HTML dokument, takže ho jde vložit do Streamlitu
(``st.iframe``) i uložit jako report a otevřít v prohlížeči.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

LWC_URL = "https://unpkg.com/lightweight-charts@5.4.0/dist/lightweight-charts.standalone.production.js"
PALETTE = ["#f59e0b", "#2563eb", "#9333ea", "#0d9488", "#db2777", "#65a30d"]
SEGMENT_COLORS = {"train": "#2563eb", "val": "#f59e0b", "test": "#9333ea"}


@dataclass
class Series:
    name: str
    values: np.ndarray
    color: str = "#2563eb"
    kind: str = "line"  # line | histogram
    width: int = 2
    decimals: int = 5


@dataclass
class Pane:
    title: str
    series: list[Series]
    height: int = 140
    price_lines: list[float] = field(default_factory=list)


def _times(index: pd.Index) -> list[int]:
    # pandas 3 drží časy v různých jednotkách (s/ms/us/ns) – vždy převést na sekundy
    return pd.DatetimeIndex(index).as_unit("s").asi8.astype(np.int64).tolist()


def _vals(values: np.ndarray, decimals: int) -> list[float | None]:
    arr = np.round(np.asarray(values, dtype=float), decimals)
    return [None if np.isnan(v) else float(v) for v in arr]


def _series_json(s: Series) -> dict:
    return {
        "name": s.name, "color": s.color, "kind": s.kind, "width": s.width,
        "decimals": s.decimals, "values": _vals(s.values, s.decimals),
    }  # fmt: skip


def price_chart_html(
    df: pd.DataFrame,
    overlays: list[Series] | None = None,
    panes: list[Pane] | None = None,
    trades: pd.DataFrame | None = None,
    events: list[tuple[pd.Timestamp, str, str]] | None = None,
    segments: list[tuple[int, int, str, str]] | None = None,
    digits: int = 5,
    height: int = 520,
    title: str = "",
) -> str:
    """Svíčkový graf s překryvnými čarami (např. JMA), panely pod grafem a obchody.

    * ``trades`` – DataFrame z ``run_backtest``: obchod = úsečka vstup→výstup
      (zelená zisk, červená ztráta) a šipka na vstupu,
    * ``events`` – značky nad svíčkou (čas, popisek, barva),
    * ``segments`` – části dat (index první svíčky, index za poslední, popisek, barva): podbarví se
      ve všech panelech, hranice dostanou svislou čáru a v liště přibudou tlačítka pro skok na část.
    """
    overlays = overlays or []
    panes = panes or []
    payload = {
        "title": title,
        "digits": digits,
        "time": _times(df.index),
        "o": _vals(df["open"], digits),
        "h": _vals(df["high"], digits),
        "l": _vals(df["low"], digits),
        "c": _vals(df["close"], digits),
        "overlays": [_series_json(s) for s in overlays],
        "panes": [
            {
                "title": p.title,
                "height": p.height,
                "priceLines": p.price_lines,
                "series": [_series_json(s) for s in p.series],
            }
            for p in panes
        ],
        "trades": [],
        "events": [],
        "segments": [[int(lo), int(hi), label, color] for lo, hi, label, color in segments or [] if hi > lo],
    }
    if trades is not None and len(trades):
        t0 = _times(trades["entry_time"])
        t1 = _times(trades["exit_time"])
        payload["trades"] = [
            [a, round(float(pa), digits), b, round(float(pb), digits), int(d), round(float(p), 1)]
            for a, pa, b, pb, d, p in zip(
                t0, trades["entry_price"], t1, trades["exit_price"], trades["direction"], trades["pips"], strict=True
            )
        ]
    payload["events"] = [[_times(pd.DatetimeIndex([when]))[0], label, color] for when, label, color in events or []]

    total_height = height + sum(p.height for p in panes)
    return (
        _TEMPLATE.replace("__LWC_URL__", LWC_URL)
        .replace("__HEIGHT__", str(total_height))
        .replace("__DATA__", json.dumps(payload, separators=(",", ":")))
    )


_TEMPLATE = """<!DOCTYPE html>
<html lang="cs"><head><meta charset="utf-8"><title>mlfx chart</title>
<script src="__LWC_URL__" crossorigin="anonymous"></script>
<style>
  html,body{margin:0;padding:0;font-family:system-ui,-apple-system,"Segoe UI",sans-serif;background:#fff;color:#1f2937}
  #bar{display:flex;gap:6px;align-items:center;padding:4px 2px 6px;flex-wrap:wrap;font-size:13px}
  #bar button{border:1px solid #d1d5db;background:#f9fafb;border-radius:6px;padding:3px 10px;cursor:pointer;font-size:12px}
  #bar button:hover{background:#eef2ff}
  #title{font-weight:600;margin-right:8px}
  #wrap{position:relative;height:__HEIGHT__px}
  #chart{position:absolute;inset:0}
  #legend{position:absolute;left:8px;top:6px;z-index:5;font-size:12px;line-height:1.5;pointer-events:none;
          background:rgba(255,255,255,.85);padding:2px 6px;border-radius:4px}
  #segs button{font-weight:600}
  .sw{display:inline-block;width:10px;height:3px;margin:0 4px 2px 8px;vertical-align:middle}
</style></head>
<body>
<div id="bar"><span id="title"></span>
  <button data-bars="96">1 den</button><button data-bars="480">1 týden</button>
  <button data-bars="2000">1 měsíc</button><button data-bars="25000">1 rok</button><button data-bars="0">Vše</button>
  <span id="segs"></span>
  <span style="color:#6b7280;margin-left:6px">kolečko = zoom, tažení = posun</span></div>
<div id="wrap"><div id="chart"></div><div id="legend"></div></div>
<script>
const D = __DATA__;
const LW = LightweightCharts;
document.getElementById('title').textContent = D.title;
const chart = LW.createChart(document.getElementById('chart'), {
  autoSize: true,
  layout: {background: {color: '#ffffff'}, textColor: '#374151', panes: {separatorColor: '#e5e7eb'}},
  grid: {vertLines: {color: '#f3f4f6'}, horzLines: {color: '#f3f4f6'}},
  timeScale: {timeVisible: true, secondsVisible: false, rightOffset: 5, minBarSpacing: 0.001},
  crosshair: {mode: 0},
});
const n = D.time.length;
const candles = new Array(n);
for (let i = 0; i < n; i++) candles[i] = {time: D.time[i], open: D.o[i], high: D.h[i], low: D.l[i], close: D.c[i]};
const main = chart.addSeries(LW.CandlestickSeries, {
  upColor: '#16a34a', downColor: '#dc2626', borderVisible: false, wickUpColor: '#16a34a', wickDownColor: '#dc2626',
  priceFormat: {type: 'price', precision: D.digits, minMove: Math.pow(10, -D.digits)},
});
main.setData(candles);

// Části dat (train/val/test): podbarvení pod svíčkami, svislá čára na hranici a popisek dole
class SegmentsPrimitive {
  constructor(segs, labels) { this.segs = segs; this.labels = labels; }
  attached(p) { this.chart = p.chart; }
  paneViews() {
    const self = this;
    return [{zOrder: () => 'bottom', renderer: () => ({draw: target => target.useMediaCoordinateSpace(({context: ctx, mediaSize}) => {
      const ts = self.chart.timeScale();
      const H = mediaSize.height, W = mediaSize.width;
      // hranice = polovina mezi svíčkami i−1 a i (logicalToCoordinate bere jen celé indexy)
      const edge = i => { const a = ts.logicalToCoordinate(i - 1), c = ts.logicalToCoordinate(i);
        return a === null || c === null ? null : (a + c) / 2; };
      self.segs.forEach((s, k) => {
        const x0 = edge(s[0]), x1 = edge(s[1]);
        if (x0 === null || x1 === null || x1 < 0 || x0 > W) return;
        ctx.fillStyle = s[3] + '14';
        ctx.fillRect(x0, 0, x1 - x0, H);
        if (k > 0 && x0 >= 0) {
          ctx.strokeStyle = s[3]; ctx.lineWidth = 2; ctx.setLineDash([6, 4]);
          ctx.beginPath(); ctx.moveTo(x0, 0); ctx.lineTo(x0, H); ctx.stroke(); ctx.setLineDash([]);
        }
        if (self.labels) {
          ctx.font = '600 12px system-ui, sans-serif';
          const w = ctx.measureText(s[2]).width + 10, x = Math.max(x0, 0) + 6;
          if (x + w > x1) return;
          ctx.fillStyle = s[3]; ctx.fillRect(x, H - 24, w, 18);
          ctx.fillStyle = '#fff'; ctx.fillText(s[2], x + 5, H - 11);
        }
      });
    })})}];
  }
}

function toData(values) {
  const out = new Array(n);
  for (let i = 0; i < n; i++) out[i] = values[i] === null ? {time: D.time[i]} : {time: D.time[i], value: values[i]};
  return out;
}
function addSeries(s, pane) {
  const def = s.kind === 'histogram' ? LW.HistogramSeries : LW.LineSeries;
  const opts = s.kind === 'histogram' ? {color: s.color, priceLineVisible: false}
    : {color: s.color, lineWidth: s.width, priceLineVisible: false, lastValueVisible: true, crosshairMarkerVisible: false};
  opts.priceFormat = {type: 'price', precision: s.decimals, minMove: Math.pow(10, -s.decimals)};
  const api = chart.addSeries(def, opts, pane);
  api.setData(toData(s.values));
  return api;
}
const legendItems = [];
D.overlays.forEach(s => legendItems.push({s, api: addSeries(s, 0)}));
D.panes.forEach((p, k) => {
  p.series.forEach((s, j) => {
    const api = addSeries(s, k + 1);
    if (j === 0 && D.segments.length) api.attachPrimitive(new SegmentsPrimitive(D.segments, false));
    legendItems.push({s, api});
    p.priceLines.forEach(v => api.createPriceLine({price: v, color: '#9ca3af', lineWidth: 1, lineStyle: 2, axisLabelVisible: false}));
  });
});
const panes = chart.panes();
D.panes.forEach((p, k) => { if (panes[k + 1]) panes[k + 1].setHeight(p.height); });

// Obchody: úsečky vstup → výstup vykreslené vlastním primitivem (rychlé i pro tisíce obchodů)
class TradesPrimitive {
  constructor(trades) { this.trades = trades; }
  attached(p) { this.chart = p.chart; this.series = p.series; }
  paneViews() {
    const self = this;
    return [{renderer: () => ({draw: target => target.useMediaCoordinateSpace(({context: ctx}) => {
      const ts = self.chart.timeScale();
      const width = ctx.canvas.clientWidth || 4000;
      ctx.lineWidth = 2.5;
      for (const t of self.trades) {
        const x1 = ts.timeToCoordinate(t[0]), x2 = ts.timeToCoordinate(t[2]);
        if (x1 === null || x2 === null || x2 < 0 || x1 > width) continue;
        const y1 = self.series.priceToCoordinate(t[1]), y2 = self.series.priceToCoordinate(t[3]);
        if (y1 === null || y2 === null) continue;
        ctx.strokeStyle = t[5] >= 0 ? 'rgba(22,163,74,0.9)' : 'rgba(220,38,38,0.9)';
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
      }
    })})}];
  }
}
if (D.segments.length) {
  main.attachPrimitive(new SegmentsPrimitive(D.segments, true));
  const segBar = document.getElementById('segs');
  D.segments.forEach(s => {
    const b = document.createElement('button');
    b.textContent = s[2].split(' ')[0]; b.title = 'Zobrazit ' + s[2]; b.style.color = s[3]; b.style.borderColor = s[3];
    b.addEventListener('click', () => chart.timeScale().setVisibleLogicalRange({from: s[0] - 5, to: s[1] + 5}));
    segBar.appendChild(b);
  });
}
const markers = [];
if (D.trades.length) {
  main.attachPrimitive(new TradesPrimitive(D.trades));
  D.trades.forEach(t => markers.push(t[4] > 0
    ? {time: t[0], position: 'belowBar', color: '#16a34a', shape: 'arrowUp', size: 0.6}
    : {time: t[0], position: 'aboveBar', color: '#dc2626', shape: 'arrowDown', size: 0.6}));
}
D.events.forEach(e => markers.push({time: e[0], position: 'aboveBar', color: e[2], shape: 'square', text: e[1]}));
markers.sort((a, b) => a.time - b.time);
if (markers.length) LW.createSeriesMarkers(main, markers);

// Legenda podle kurzoru
const legend = document.getElementById('legend');
const fmt = (v, d) => (v === undefined || v === null) ? '–' : Number(v).toFixed(d);
function renderLegend(param) {
  let idx = n - 1;
  if (param && param.time !== undefined) { const t = param.time; let lo = 0, hi = n - 1;
    while (lo < hi) { const m = (lo + hi) >> 1; if (D.time[m] < t) lo = m + 1; else hi = m; } idx = lo; }
  const dt = new Date(D.time[idx] * 1000).toISOString().replace('T', ' ').slice(0, 16);
  const seg = D.segments.find(s => idx >= s[0] && idx < s[1]);
  let html = (seg ? `<b style="color:${seg[3]}">${seg[2]}</b> · ` : '') + `<b>${dt}</b> O ${fmt(D.o[idx], D.digits)} H ${fmt(D.h[idx], D.digits)} L ${fmt(D.l[idx], D.digits)} C ${fmt(D.c[idx], D.digits)}`;
  legendItems.forEach(({s}) => { html += `<span class="sw" style="background:${s.color}"></span>${s.name} ${fmt(s.values[idx], s.decimals ?? 2)}`; });
  legend.innerHTML = html;
}
chart.subscribeCrosshairMove(renderLegend);
renderLegend(null);

function showLast(bars) {
  if (!bars || bars >= n) chart.timeScale().fitContent();
  else chart.timeScale().setVisibleLogicalRange({from: n - bars, to: n + 5});
}
document.querySelectorAll('#bar button').forEach(b => b.addEventListener('click', () => showLast(+b.dataset.bars)));
showLast(2000);
</script></body></html>
"""


def learning_curve_figure(history: list[dict]):
    """Plotly graf průběhu učení: ztráty train/val a metriky validace."""
    from plotly.subplots import make_subplots

    h = pd.DataFrame(history)
    fig = make_subplots(
        rows=1, cols=2, subplot_titles=("Ztráta (nižší = lepší)", "Validace: hit rate a edge"),
        specs=[[{}, {"secondary_y": True}]],
    )  # fmt: skip
    if len(h):
        fig.add_scatter(x=h["epoch"], y=h["train_loss"], name="train loss", mode="lines+markers", row=1, col=1)
        fig.add_scatter(x=h["epoch"], y=h["val_loss"], name="val loss", mode="lines+markers", row=1, col=1)
        best = h[h["best"]] if "best" in h else h.iloc[0:0]
        if len(best):
            fig.add_scatter(
                x=best["epoch"], y=best["val_loss"], name="nové nejlepší", mode="markers",
                marker={"symbol": "star", "size": 11, "color": "#f59e0b"}, row=1, col=1,
            )  # fmt: skip
        fig.add_scatter(x=h["epoch"], y=100 * h["val_hit_rate"], name="hit rate %", mode="lines", row=1, col=2)
        fig.add_scatter(
            x=h["epoch"], y=h["val_edge"], name="edge (y·signál)", mode="lines", row=1, col=2, secondary_y=True
        )
    fig.update_layout(height=380, margin={"l": 40, "r": 20, "t": 40, "b": 30}, legend={"orientation": "h", "y": -0.18})
    fig.update_xaxes(title_text="epocha")
    return fig
