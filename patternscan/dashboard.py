"""
Pattern Dashboard (registry-driven)
===================================
Builds ONE interactive HTML page that scans a basket of stocks for every
registered pattern and lets you filter client-side by stock and by pattern
(chart / candlestick groups). Toggling a pattern shows/hides its overlays
instantly without re-scanning.

    python -m patternscan.dashboard
    python -m patternscan.dashboard --tickers NVDA,AAPL,TSLA --period 5y
"""

import argparse
import webbrowser
from pathlib import Path
from typing import Dict

import plotly.graph_objs as go

from patternscan import registry
from patternscan._render import render
from patternscan.data_fetcher import fetch_stock_data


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


def build_chart(tk, df):
    counts: Dict[str, int] = {}
    fig = go.Figure(data=[go.Candlestick(
        x=df["Date"], open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="price")])
    fig.data[0].legendgroup = "price"

    for pat in registry.all_patterns():
        try:
            dets = pat.detect(df)
        except Exception as e:
            print(f"    [{tk}/{pat.key}] {e}")
            continue
        if not dets:
            continue
        counts[pat.key] = len(dets)
        shapes = []
        for d in dets:
            shapes.extend(pat.draw(df, d))
        render(fig, df, shapes, pat.color, legendgroup=pat.key, key=pat.key)

    fig.update_layout(
        template="plotly_dark", xaxis_rangeslider_visible=False,
        margin=dict(l=20, r=20, t=10, b=20), height=460,
        xaxis=dict(type="date", rangebreaks=[dict(bounds=["sat", "mon"])]))
    return fig, counts


def write_dashboard(charts, counts_by_tk, totals, out_path):
    chart_pats = registry.chart_patterns()
    cand_pats = registry.candlestick_patterns()
    names = {p.key: p.name for p in registry.all_patterns()}

    def chip(p, total):
        return (f"<label class='chip'><input type='checkbox' class='pat' "
                f"value='{p.key}' checked> {p.name} "
                f"<span class='ct'>{total}</span></label>")

    chart_chips = "".join(chip(p, totals.get(p.key, 0)) for p in chart_pats)
    cand_chips = "".join(chip(p, totals.get(p.key, 0)) for p in cand_pats)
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
        ".chip input{margin-right:6px}.ct{color:#777;font-size:11px}",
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
        f"<div class='tag'>{len(charts)} stocks · {len(chart_pats)} chart + "
        f"{len(cand_pats)} candlestick patterns</div>",
        "<h3>Stocks</h3>",
        "<div class='row'>" + basket_btns +
        "<button id='allStk'>All</button><button id='noStk'>None</button></div>",
        "<div id='stocks'>" + stock_chips + "</div>",
        "<h3>Chart patterns</h3>",
        "<div class='row'><button class='selgrp' data-grp='chart'>All</button>"
        "<button class='clrgrp' data-grp='chart'>None</button></div>",
        "<div id='chartPats'>" + chart_chips + "</div>",
        "<h3>Candlestick patterns</h3>",
        "<div class='row'><button class='selgrp' data-grp='cand'>All</button>"
        "<button class='clrgrp' data-grp='cand'>None</button></div>",
        "<div id='candPats'>" + cand_chips + "</div>",
        "</div><div class='main'>",
    ]

    include_js = True
    for tk, fig in charts.items():
        c = counts_by_tk.get(tk, {})
        summ = " · ".join(f"{names.get(k, k)}:{v}"
                          for k, v in sorted(c.items(), key=lambda kv: -kv[1])[:4])
        parts.append(f"<div class='card' id='wrap_{tk}'>"
                     f"<h2>{tk} <span class='tag'>{sum(c.values())} detections · {summ}</span></h2>")
        parts.append(fig.to_html(full_html=False,
                                 include_plotlyjs="cdn" if include_js else False,
                                 div_id=f"chart_{tk}"))
        parts.append("</div>")
        include_js = False

    parts.append("</div></div>")
    parts.append("""
<script>
const TKS = %s;
function selPats(){return new Set([...document.querySelectorAll('.pat:checked')].map(e=>e.value));}
function selStocks(){return new Set([...document.querySelectorAll('.stk:checked')].map(e=>e.value));}
function applyPats(tk){
  const gd=document.getElementById('chart_'+tk);
  if(!gd||!gd.data)return;
  const sel=selPats();
  Plotly.restyle(gd,{visible:gd.data.map(tr=>tr.legendgroup==='price'?true:sel.has(tr.legendgroup))});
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
  document.querySelectorAll('.stk').forEach(c=>c.checked=set.has(c.value));applyStocks();
});
document.getElementById('allStk').onclick=()=>{document.querySelectorAll('.stk').forEach(c=>c.checked=true);applyStocks();};
document.getElementById('noStk').onclick=()=>{document.querySelectorAll('.stk').forEach(c=>c.checked=false);applyStocks();};
document.querySelectorAll('.selgrp').forEach(b=>b.onclick=()=>{document.querySelectorAll('#'+(b.dataset.grp==='chart'?'chartPats':'candPats')+' .pat').forEach(c=>c.checked=true);applyAllPats();});
document.querySelectorAll('.clrgrp').forEach(b=>b.onclick=()=>{document.querySelectorAll('#'+(b.dataset.grp==='chart'?'chartPats':'candPats')+' .pat').forEach(c=>c.checked=false);applyAllPats();});
window.addEventListener('load',()=>{setTimeout(applyStocks,300);});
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

    charts, counts_by_tk, totals = {}, {}, {}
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
