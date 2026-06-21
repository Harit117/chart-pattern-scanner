"""
Pattern Dashboard — all chart + candlestick patterns, filterable
================================================================
Builds ONE interactive HTML page that scans a basket of stocks for every
pattern (11 chart patterns + 15 candlestick patterns) and lets you filter
client-side by:
  - Stock      (checkboxes + quick-select baskets)
  - Pattern    (checkboxes, grouped Chart / Candlestick)

Each stock gets one candlestick chart; every detected pattern is drawn as
toggleable overlay traces (grouped by pattern), so checking/unchecking a
pattern shows/hides it instantly without re-scanning.

Run from repo root:
    python -m patternscan.backtest_dashboard
    python -m patternscan.backtest_dashboard --tickers NVDA,AAPL,TSLA --period 2y
"""

import argparse
import webbrowser
from pathlib import Path
from typing import Dict, List

import numpy as np
import plotly.graph_objs as go

from patternscan.data_fetcher import fetch_stock_data

# ── chart-pattern detectors ─────────────────────────────────────────────
from patternscan.ascending_base_detector import AscendingBaseDetector
from patternscan.backtest_ascending_base import build_arcs
from patternscan.ascending_triangle_detector import detect_ascending_triangles, make_config
from patternscan.falling_wedge import detect_falling_wedge
from patternscan.rising_wedge import detect_rising_wedge
from patternscan.descending_triangle_detector import detect_descending_triangle
from patternscan.symmetrical_triangle import detect_symmetrical_triangle
from patternscan.inverse_head_shoulders import detect_inverse_head_shoulders, InvHSConfig
from patternscan.head_shoulders import detect_head_shoulders, HSConfig
from patternscan.cup_handle_curved import detect_curved_cup_with_handle
from patternscan.cup_without_handle_curved import detect_curved_cup_without_handle
from patternscan.double_top_bottom import detect_double

# ── candlestick detectors ───────────────────────────────────────────────
from patternscan.candlestick_patterns import ALL_CANDLESTICK_DETECTORS, CANDLESTICK_NAMES


# Broad basket; the UI lets you pick which to show. Quick-select baskets below.
DEFAULT_TICKERS = [
    "NVDA", "AAPL", "MSFT", "GOOGL", "META", "AMZN", "NFLX", "TSLA", "AMD",
    "INTC", "CSCO", "PYPL", "COIN", "KO", "JNJ", "PG", "XOM", "PFE", "CAT", "HD",
]

BASKETS = {
    "Mega-cap Tech": ["NVDA", "AAPL", "MSFT", "GOOGL", "META", "AMZN", "NFLX"],
    "High Volatility": ["TSLA", "AMD", "COIN", "PYPL", "NVDA"],
    "Defensive": ["KO", "JNJ", "PG", "XOM", "PFE"],
    "Industrials/Other": ["CAT", "HD", "CSCO", "INTC"],
}

# pattern key -> (display name, colour)
CHART_PATTERNS = {
    "ascending_base":       ("Ascending Base", "#4caf50"),
    "ascending_triangle":   ("Ascending Triangle", "#26c6da"),
    "descending_triangle":  ("Descending Triangle", "#ffa726"),
    "symmetrical_triangle": ("Symmetrical Triangle", "#ffee58"),
    "falling_wedge":        ("Falling Wedge", "#ab47bc"),
    "rising_wedge":         ("Rising Wedge", "#ef5350"),
    "inverse_hs":           ("Inverse H&S", "#66bb6a"),
    "head_shoulders":       ("Head & Shoulders", "#e53935"),
    "cup_with_handle":      ("Cup With Handle", "#ec407a"),
    "cup_without_handle":   ("Cup Without Handle", "#7e57c2"),
    "double":               ("Double Bottom/Top", "#42a5f5"),
}


# ── shape builders (decouple detection from plotly) ─────────────────────
# A "shape" is a small dict the renderer turns into a Scatter trace.

def _ln(xs, ys, dash=None):
    return {"mode": "lines", "x": list(xs), "y": list(ys), "dash": dash}


def _mk(xs, ys, symbol="diamond"):
    return {"mode": "markers", "x": list(xs), "y": list(ys), "symbol": symbol}


def _star(x, y):
    return {"mode": "markers", "x": [x], "y": [y], "symbol": "star", "size": 13}


# Each adapter returns (n_detections, list_of_shapes) for one chart pattern.

def adapt_ascending_base(df):
    shapes, n = [], 0
    for p in AscendingBaseDetector().detect(df):
        n += 1
        shapes.append(_ln([p.start_idx, p.breakout_idx], [p.base_high, p.base_high]))
        for xs, ys in build_arcs(df, p):
            shapes.append(_ln(xs, ys))
        shapes.append(_mk(p.pivot_idxs, p.pivot_lows, "triangle-up"))
        shapes.append(_star(p.breakout_idx, float(df["Close"].iloc[p.breakout_idx])))
    return n, shapes


def adapt_ascending_triangle(df):
    shapes, n = [], 0
    for p in detect_ascending_triangles(df, make_config("medium_vol")):
        n += 1
        shapes.append(_ln([p.start_idx, p.breakout_idx],
                          [p.resistance_level, p.resistance_level]))
        xr = list(range(p.start_idx, p.end_idx + 1))
        shapes.append(_ln(xr, [p.support_slope * x + p.support_intercept for x in xr]))
        shapes.append(_mk(p.resistance_touches,
                          [df["High"].iloc[i] for i in p.resistance_touches], "triangle-down"))
        shapes.append(_mk(p.support_lows,
                          [df["Low"].iloc[i] for i in p.support_lows], "triangle-up"))
        shapes.append(_star(p.breakout_idx, float(df["Close"].iloc[p.breakout_idx])))
    return n, shapes


def _wedge_like(df, patterns, entry_key):
    shapes, n = [], 0
    for p in patterns:
        n += 1
        r, s = p["lines"]["resistance"], p["lines"]["support"]
        rx = list(range(r["start_idx"], r["end_idx"] + 1))
        sx = list(range(s["start_idx"], s["end_idx"] + 1))
        shapes.append(_ln(rx, [r["slope"] * x + r["intercept"] for x in rx]))
        shapes.append(_ln(sx, [s["slope"] * x + s["intercept"] for x in sx]))
        shapes.append(_mk([t["x"] for t in p["points"]["resistance_touches"]],
                          [t["y"] for t in p["points"]["resistance_touches"]], "triangle-down"))
        shapes.append(_mk([t["x"] for t in p["points"]["support_touches"]],
                          [t["y"] for t in p["points"]["support_touches"]], "triangle-up"))
        e = p["points"][entry_key]
        shapes.append(_star(e["x"], e["y"]))
    return n, shapes


def adapt_falling_wedge(df):
    return _wedge_like(df, detect_falling_wedge(df)["patterns"], "breakout")


def adapt_rising_wedge(df):
    return _wedge_like(df, detect_rising_wedge(df)["patterns"], "breakdown")


def adapt_symmetrical(df):
    return _wedge_like(df, detect_symmetrical_triangle(df)["patterns"], "breakout")


def adapt_descending_triangle(df):
    shapes, n = [], 0
    for p in detect_descending_triangle(df)["patterns"]:
        n += 1
        sup, res = p["lines"]["support"], p["lines"]["resistance"]
        shapes.append(_ln([sup["start_idx"], sup["end_idx"]],
                          [sup["intercept"], sup["intercept"]]))
        rx = list(range(res["start_idx"], res["end_idx"] + 1))
        shapes.append(_ln(rx, [res["slope"] * x + res["intercept"] for x in rx]))
        shapes.append(_mk([t["x"] for t in p["points"]["support_touches"]],
                          [t["y"] for t in p["points"]["support_touches"]], "triangle-up"))
        shapes.append(_mk([t["x"] for t in p["points"]["resistance_touches"]],
                          [t["y"] for t in p["points"]["resistance_touches"]], "triangle-down"))
        shapes.append(_star(p["points"]["breakdown"]["x"], p["points"]["breakdown"]["y"]))
    return n, shapes


def _hs_like(df, patterns, entry_meta_key):
    shapes, n = [], 0
    for p in patterns:
        bo = p["meta"].get(entry_meta_key)
        if bo is None:
            continue
        n += 1
        pts, neck = p["points"], p["lines"]["neckline"]
        order = ["left_shoulder", "head", "right_shoulder"]
        fx = [pts["left_shoulder"]["x"], neck[0]["x"], pts["head"]["x"],
              neck[1]["x"], pts["right_shoulder"]["x"]]
        fy = [pts["left_shoulder"]["y"], neck[0]["y"], pts["head"]["y"],
              neck[1]["y"], pts["right_shoulder"]["y"]]
        shapes.append(_ln(fx, fy))
        shapes.append(_mk(fx, fy, "diamond"))
        shapes.append(_ln([neck[0]["x"], neck[1]["x"]],
                          [neck[0]["y"], neck[1]["y"]], dash="dot"))
        shapes.append(_star(bo, float(df["Close"].iloc[bo])))
    return n, shapes


def adapt_inverse_hs(df):
    return _hs_like(df, detect_inverse_head_shoulders(
        df, InvHSConfig(require_breakout=True))["patterns"], "breakout_idx")


def adapt_head_shoulders(df):
    return _hs_like(df, detect_head_shoulders(
        df, HSConfig(require_breakdown=True))["patterns"], "breakdown_idx")


def _cup_like(df, patterns, with_handle):
    shapes, n = [], 0
    for p in patterns:
        n += 1
        pts, curve = p["points"], p["curve"]
        shapes.append(_ln(curve["x"], curve["y"]))
        rim_y = max(pts["left_rim"]["y"], pts["right_rim"]["y"])
        shapes.append(_ln([pts["left_rim"]["x"], pts["breakout"]["x"]],
                          [rim_y, rim_y], dash="dash"))
        keys = ["left_rim", "cup_low", "right_rim"] + (["handle_low"] if with_handle else [])
        shapes.append(_mk([pts[k]["x"] for k in keys],
                          [pts[k]["y"] for k in keys], "diamond"))
        shapes.append(_star(pts["breakout"]["x"], pts["breakout"]["y"]))
    return n, shapes


def adapt_cup_with_handle(df):
    return _cup_like(df, detect_curved_cup_with_handle(df)["patterns"], True)


def adapt_cup_without_handle(df):
    return _cup_like(df, detect_curved_cup_without_handle(df)["patterns"], False)


def adapt_double(df):
    shapes, n = [], 0
    for p in detect_double(df)["patterns"]:
        n += 1
        pts, neck = p["points"], p["lines"]["neckline"]
        sx = [pts["p1"]["x"], pts["mid"]["x"], pts["p2"]["x"]]
        sy = [pts["p1"]["y"], pts["mid"]["y"], pts["p2"]["y"]]
        shapes.append(_ln(sx, sy))
        shapes.append(_mk(sx, sy, "diamond"))
        shapes.append(_ln([neck[0]["x"], neck[1]["x"]],
                          [neck[0]["y"], neck[1]["y"]], dash="dot"))
        shapes.append(_star(pts["breakout"]["x"], pts["breakout"]["y"]))
    return n, shapes


CHART_ADAPTERS = {
    "ascending_base": adapt_ascending_base,
    "ascending_triangle": adapt_ascending_triangle,
    "descending_triangle": adapt_descending_triangle,
    "symmetrical_triangle": adapt_symmetrical,
    "falling_wedge": adapt_falling_wedge,
    "rising_wedge": adapt_rising_wedge,
    "inverse_hs": adapt_inverse_hs,
    "head_shoulders": adapt_head_shoulders,
    "cup_with_handle": adapt_cup_with_handle,
    "cup_without_handle": adapt_cup_without_handle,
    "double": adapt_double,
}


# ── figure building ─────────────────────────────────────────────────────

def add_shapes(fig, df, key, color, shapes):
    dates = df["Date"]
    for s in shapes:
        xd = [dates[int(i)] for i in s["x"]]
        if s["mode"] == "lines":
            fig.add_scatter(x=xd, y=s["y"], mode="lines", legendgroup=key,
                            name=key, showlegend=False,
                            line=dict(color=color, width=2,
                                      dash=s.get("dash")))
        else:
            fig.add_scatter(x=xd, y=s["y"], mode="markers", legendgroup=key,
                            name=key, showlegend=False,
                            marker=dict(color=color, size=s.get("size", 9),
                                        symbol=s.get("symbol", "diamond"),
                                        line=dict(width=0.5, color="white")))


def add_candles(fig, df, key, signal, idxs, prices):
    color = "#26a69a" if signal == "bullish" else "#ef5350"
    symbol = "triangle-up" if signal == "bullish" else "triangle-down"
    dates = [df["Date"][int(i)] for i in idxs]
    fig.add_scatter(x=dates, y=prices, mode="markers", legendgroup=key, name=key,
                    showlegend=False,
                    marker=dict(color=color, size=10, symbol=symbol,
                                line=dict(width=0.5, color="white")))


def build_chart(tk, df):
    counts: Dict[str, int] = {}
    fig = go.Figure(data=[go.Candlestick(
        x=df["Date"], open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="price")])
    fig.data[0].legendgroup = "price"

    # chart patterns
    for key, (name, color) in CHART_PATTERNS.items():
        try:
            n, shapes = CHART_ADAPTERS[key](df)
        except Exception as e:
            print(f"    [{tk}/{key}] {e}")
            continue
        if n:
            counts[key] = n
            add_shapes(fig, df, key, color, shapes)

    # candlestick patterns
    for key, detector in ALL_CANDLESTICK_DETECTORS.items():
        try:
            pats = detector(df)["patterns"]
        except Exception as e:
            print(f"    [{tk}/{key}] {e}")
            continue
        if not pats:
            continue
        counts[key] = len(pats)
        idxs = [p["idx"] for p in pats]
        prices = [p["price"] for p in pats]
        # all share one signal field per pattern; colour by first
        add_candles(fig, df, key, pats[0].get("signal", "bullish"), idxs, prices)

    fig.update_layout(
        template="plotly_dark", xaxis_rangeslider_visible=False,
        margin=dict(l=20, r=20, t=10, b=20), height=460,
        xaxis=dict(type="date", rangebreaks=[dict(bounds=["sat", "mon"])]))
    return fig, counts


# ── HTML assembly ───────────────────────────────────────────────────────

def write_dashboard(charts, counts_by_tk, totals, out_path):
    cand_keys = list(ALL_CANDLESTICK_DETECTORS.keys())

    def chip(key, name, total):
        return (f"<label class='chip'><input type='checkbox' class='pat' "
                f"value='{key}' checked> {name} "
                f"<span class='ct'>{total}</span></label>")

    chart_chips = "".join(chip(k, CHART_PATTERNS[k][0], totals.get(k, 0))
                          for k in CHART_PATTERNS)
    cand_chips = "".join(chip(k, CANDLESTICK_NAMES[k], totals.get(k, 0))
                         for k in cand_keys)

    stock_chips = "".join(
        f"<label class='chip'><input type='checkbox' class='stk' value='{tk}' "
        f"{'checked' if i < 6 else ''}> {tk}</label>"
        for i, tk in enumerate(charts))

    basket_btns = "".join(
        f"<button class='basket' data-tk='{','.join(v)}'>{name}</button>"
        for name, v in BASKETS.items())

    parts = [
        "<html><head><meta charset='utf-8'><title>Pattern Dashboard</title>",
        "<style>",
        "body{background:#0d0d0d;color:#eee;font-family:system-ui,sans-serif;margin:0}",
        ".wrap{display:flex}",
        ".side{width:300px;flex:0 0 300px;background:#141414;padding:16px;"
        "height:100vh;overflow-y:auto;position:sticky;top:0;border-right:1px solid #262626}",
        ".main{flex:1;padding:16px 22px;min-width:0}",
        "h1{font-size:20px;margin:0 0 4px}h3{font-size:13px;color:#9ad;margin:18px 0 8px;"
        "text-transform:uppercase;letter-spacing:.5px}",
        ".chip{display:block;font-size:13px;padding:4px 2px;cursor:pointer;color:#ccc}",
        ".chip input{margin-right:6px}",
        ".ct{color:#777;font-size:11px}",
        ".row{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:6px}",
        "button{background:#222;color:#ccc;border:1px solid #333;border-radius:6px;"
        "padding:4px 8px;font-size:12px;cursor:pointer}button:hover{background:#2c2c2c}",
        ".basket{background:#1b2a1b;border-color:#2e4d2e}",
        ".card{background:#141414;border:1px solid #262626;border-radius:10px;"
        "margin-bottom:18px;padding:6px 10px}",
        ".card h2{font-size:15px;margin:6px 4px;color:#ddd}",
        ".tag{display:inline-block;font-size:11px;color:#888;margin-left:8px}",
        ".hidden{display:none}",
        "</style></head><body><div class='wrap'>",

        "<div class='side'>",
        "<h1>Pattern Dashboard</h1>",
        f"<div class='tag'>{len(charts)} stocks · "
        f"{len(CHART_PATTERNS)} chart + {len(cand_keys)} candlestick patterns</div>",

        "<h3>Stocks</h3>",
        "<div class='row'>" + basket_btns +
        "<button id='allStk'>All</button><button id='noStk'>None</button></div>",
        "<div id='stocks'>" + stock_chips + "</div>",

        "<h3>Chart patterns</h3>",
        "<div class='row'><button class='selgrp' data-grp='chart'>All</button>"
        "<button class='clrgrp' data-grp='chart'>None</button></div>",
        "<div id='chartPats' data-grp='chart'>" + chart_chips + "</div>",

        "<h3>Candlestick patterns</h3>",
        "<div class='row'><button class='selgrp' data-grp='cand'>All</button>"
        "<button class='clrgrp' data-grp='cand'>None</button></div>",
        "<div id='candPats' data-grp='cand'>" + cand_chips + "</div>",
        "</div>",  # side

        "<div class='main' id='main'>",
    ]

    include_js = True
    for tk, fig in charts.items():
        c = counts_by_tk.get(tk, {})
        summ = " · ".join(f"{CHART_PATTERNS.get(k, (CANDLESTICK_NAMES.get(k, k),))[0]}:{v}"
                          for k, v in sorted(c.items(), key=lambda kv: -kv[1])[:4])
        parts.append(f"<div class='card' id='wrap_{tk}'>"
                     f"<h2>{tk} <span class='tag'>{sum(c.values())} detections · {summ}</span></h2>")
        parts.append(fig.to_html(full_html=False, include_plotlyjs="cdn" if include_js else False,
                                 div_id=f"chart_{tk}"))
        parts.append("</div>")
        include_js = False

    parts.append("</div></div>")  # main, wrap

    parts.append("""
<script>
const TKS = %s;
function selStocks(){return new Set([...document.querySelectorAll('.stk:checked')].map(e=>e.value));}
function selPats(){return new Set([...document.querySelectorAll('.pat:checked')].map(e=>e.value));}

function applyPats(tk){
  const gd=document.getElementById('chart_'+tk);
  if(!gd||!gd.data)return;
  const sel=selPats();
  const vis=gd.data.map(tr=>tr.legendgroup==='price'?true:sel.has(tr.legendgroup));
  Plotly.restyle(gd,{visible:vis});
}
function applyStocks(){
  const sel=selStocks();
  TKS.forEach(tk=>{
    const w=document.getElementById('wrap_'+tk);
    const show=sel.has(tk);
    w.classList.toggle('hidden',!show);
    if(show){const gd=document.getElementById('chart_'+tk);if(gd&&gd.data){Plotly.Plots.resize(gd);applyPats(tk);}}
  });
}
function applyAllPats(){TKS.forEach(tk=>{if(!document.getElementById('wrap_'+tk).classList.contains('hidden'))applyPats(tk);});}

document.addEventListener('change',e=>{
  if(e.target.classList.contains('stk'))applyStocks();
  if(e.target.classList.contains('pat'))applyAllPats();
});
document.querySelectorAll('.basket').forEach(b=>b.onclick=()=>{
  const set=new Set(b.dataset.tk.split(','));
  document.querySelectorAll('.stk').forEach(c=>c.checked=set.has(c.value));
  applyStocks();
});
document.getElementById('allStk').onclick=()=>{document.querySelectorAll('.stk').forEach(c=>c.checked=true);applyStocks();};
document.getElementById('noStk').onclick=()=>{document.querySelectorAll('.stk').forEach(c=>c.checked=false);applyStocks();};
document.querySelectorAll('.selgrp').forEach(b=>b.onclick=()=>{document.querySelectorAll('#'+(b.dataset.grp==='chart'?'chartPats':'candPats')+' .pat').forEach(c=>c.checked=true);applyAllPats();});
document.querySelectorAll('.clrgrp').forEach(b=>b.onclick=()=>{document.querySelectorAll('#'+(b.dataset.grp==='chart'?'chartPats':'candPats')+' .pat').forEach(c=>c.checked=false);applyAllPats();});

window.addEventListener('load',()=>{setTimeout(()=>{applyStocks();},300);});
</script>
""" % ([tk for tk in charts]))

    parts.append("</body></html>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default=",".join(DEFAULT_TICKERS))
    ap.add_argument("--period", default="2y")
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()

    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    print(f"\nDashboard — scanning {len(tickers)} tickers over {args.period}...")

    charts, counts_by_tk = {}, {}
    totals: Dict[str, int] = {}
    for tk in tickers:
        try:
            df = fetch_stock_data(tk, "1d", args.period)
        except Exception as e:
            print(f"  {tk:<6} ERROR: {e}")
            continue
        if df.empty or len(df) < 80:
            print(f"  {tk:<6} insufficient data")
            continue
        fig, counts = build_chart(tk, df)
        charts[tk] = fig
        counts_by_tk[tk] = counts
        for k, v in counts.items():
            totals[k] = totals.get(k, 0) + v
        print(f"  {tk:<6} {sum(counts.values())} detections")

    out = Path(__file__).resolve().parent / "pattern_dashboard.html"
    write_dashboard(charts, counts_by_tk, totals, out)
    print(f"\nDashboard written to: {out}")
    if not args.no_open:
        webbrowser.open(out.as_uri())


if __name__ == "__main__":
    main()
