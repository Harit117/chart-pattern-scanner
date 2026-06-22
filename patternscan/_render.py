"""
Shape helpers + renderer
========================
Patterns describe themselves with lightweight "shape" dicts so their drawing
logic stays free of Plotly details and works for both the dashboard (toggleable
overlays grouped by pattern) and the per-pattern report pages.

A shape is one of:
  {"mode": "lines",   "x": [...], "y": [...], "dash": None|"dot"|"dash"}
  {"mode": "markers", "x": [...], "y": [...], "symbol": "diamond"|...}
  {"mode": "star",    "x": [i],   "y": [price]}
"""


def ln(xs, ys, dash=None):
    return {"mode": "lines", "x": list(xs), "y": list(ys), "dash": dash}


def mk(xs, ys, symbol="diamond"):
    return {"mode": "markers", "x": list(xs), "y": list(ys), "symbol": symbol}


def star(x, y):
    return {"mode": "star", "x": [x], "y": [y]}


def render(fig, df, shapes, color, legendgroup=None, key=None):
    """Add a pattern's shapes to a figure, batched into as few traces as possible.

    Lines are grouped by dash style (None-separated); markers grouped by symbol.
    """
    dates = df["Date"]
    show = False                       # never clutter the legend

    line_groups = {}                   # dash -> ([x], [y])
    mark_groups = {}                   # symbol -> ([x], [y])
    stars_x, stars_y = [], []

    for s in shapes:
        if s["mode"] == "lines":
            gx, gy = line_groups.setdefault(s.get("dash"), ([], []))
            gx.extend([dates[int(i)] for i in s["x"]] + [None])
            gy.extend(list(s["y"]) + [None])
        elif s["mode"] == "markers":
            gx, gy = mark_groups.setdefault(s.get("symbol", "diamond"), ([], []))
            gx.extend([dates[int(i)] for i in s["x"]])
            gy.extend(list(s["y"]))
        elif s["mode"] == "star":
            stars_x.extend([dates[int(i)] for i in s["x"]])
            stars_y.extend(list(s["y"]))

    for dash, (gx, gy) in line_groups.items():
        fig.add_scatter(x=gx, y=gy, mode="lines", legendgroup=legendgroup,
                        name=key or "", showlegend=show,
                        line=dict(color=color, width=2, dash=dash))
    for symbol, (gx, gy) in mark_groups.items():
        fig.add_scatter(x=gx, y=gy, mode="markers", legendgroup=legendgroup,
                        name=key or "", showlegend=show,
                        marker=dict(color=color, size=9, symbol=symbol,
                                    line=dict(width=0.5, color="white")))
    if stars_x:
        fig.add_scatter(x=stars_x, y=stars_y, mode="markers", legendgroup=legendgroup,
                        name=key or "", showlegend=show,
                        marker=dict(color=color, size=13, symbol="star",
                                    line=dict(width=1, color="white")))
