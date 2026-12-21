"""Plot the NFE-vs-quality frontier from ``eval.frontier`` output (the write-up figure).

Turns the JSON written by ``enhancer_flow.eval.frontier`` into the headline
Pareto figure: quality (FBD, lower is better) against sampling cost (NFE, log
scale), with each generative method as its own series and the on-target MAE shown
as a companion panel. This is the single image that answers the second half of
the project's central question — *can we cut generation to 1–2 steps without
losing quality?*

    # produce the figure from a frontier run's JSON
    python -m enhancer_flow.eval.plot_frontier --in runs/frontier.json --out runs/frontier.png

    # self-contained demo (writes a synthetic JSON, then plots it)
    python -m enhancer_flow.eval.plot_frontier --demo --out frontier_demo.png

Expected JSON schema (produced by ``eval.frontier``):
    {
      "points": [                     # one per (method, NFE), mean over seeds
        {"method": "dirichlet_ode", "nfe": 100, "fbd": .., "fbd_std": ..,
         "on_target_mae": .., "on_target_mae_std": .., "guided": false, ...},
        ...
      ],
      "pareto_minus_fbd": [[nfe, -fbd], ...],  # optional, recomputed if absent
      "mae_floors": {"random_real": .., "best_n_real": .., "n": ..}   # optional reference
                                               # lines on the MAE panel (real-data MAE)
    }
``*_std`` (error bars) and ``guided`` (hollow markers) are optional, so single-seed
JSON from older runs still plots. ``nfe`` is compute cost: a classifier-free-guided
step counts 2 (see ``eval.frontier``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# Matplotlib is intentionally NOT a core dependency (keeps training installs
# light); it is only needed to render the figure. Import lazily with a clear hint.
try:
    import matplotlib

    matplotlib.use("Agg")  # headless: write files, no display needed on the node
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullFormatter, ScalarFormatter
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "plot_frontier needs matplotlib: pip install matplotlib"
    ) from e


# Stable, colorblind-friendly styling per method. Labels are human-readable.
_METHOD_STYLE = {
    "dirichlet_ode":   {"label": "Dirichlet ODE",        "color": "#1f77b4", "marker": "o"},
    "dirichlet_ode_analytic": {"label": "ODE, analytic", "color": "#417b5a", "marker": "p"},
    "dirichlet_ode_plain": {"label": "ODE, plain (w=1)", "color": "#264653", "marker": "v"},
    "dirichlet_ode_log_grid": {"label": "ODE, log grid", "color": "#c94b2a", "marker": "D"},
    "reflow_1step": {"label": "Reflow, 1 step", "color": "#596dae", "marker": "p"},
    "distilled_1step": {"label": "Distilled (1-step)",   "color": "#d62728", "marker": "s"},
    "flow_map":        {"label": "Flow map",             "color": "#2ca02c", "marker": "D"},
    "ar":              {"label": "Autoregressive",       "color": "#9467bd", "marker": "^"},
    "diffusion":       {"label": "Masked diffusion",     "color": "#ff7f0e", "marker": "v"},
    "dfm":             {"label": "Discrete FM",          "color": "#8c564b", "marker": "P"},
}


# Variants of one base method (e.g. the eight flow-map loss combos) each get their own
# color + marker so they can be told apart; variant 0 keeps the base method's color.
# These avoid the blue/red used for the ODE / distilled series.
_VARIANT_LINESTYLES = ["-", "--", "-.", ":"]
_VARIANT_MARKERS = ["D", "X", "h", "<", ">", "p", "*", "P"]
_VARIANT_COLORS = ["#ff7f0e", "#9467bd", "#17becf", "#8c564b", "#e377c2", "#bcbd22", "#7f7f7f"]


def _base(method: str) -> str | None:
    """Longest ``_METHOD_STYLE`` key that is ``method`` or a ``<key>_`` prefix of it,
    so a variant like ``flow_map_endpoint`` is styled as a flow map."""
    if method in _METHOD_STYLE:
        return method
    matches = [k for k in _METHOD_STYLE if method.startswith(k + "_")]
    return max(matches, key=len) if matches else None


def _style(method: str, variant: int = 0) -> dict:
    """Style for ``method``. Variants of one base method (``flow_map_*``) differ in
    color, marker and linestyle, ``variant`` being their order of appearance (variant 0
    keeps the base method's color)."""
    base = _base(method)
    if base is None:
        return {"label": method, "color": "#555555", "marker": "x", "ls": "-"}
    st = dict(_METHOD_STYLE[base])
    st["ls"] = _VARIANT_LINESTYLES[variant % len(_VARIANT_LINESTYLES)]
    if method != base:
        st["label"] = f"{st['label']} ({method[len(base) + 1:].replace('_', ' ')})"
        if variant:
            st["marker"] = _VARIANT_MARKERS[variant % len(_VARIANT_MARKERS)]
            st["color"] = _VARIANT_COLORS[(variant - 1) % len(_VARIANT_COLORS)]
    return st


def _group_by_method(points: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for p in points:
        groups.setdefault(p["method"], []).append(p)
    for rows in groups.values():
        rows.sort(key=lambda r: r["nfe"])  # ascending NFE for clean lines
    return groups


def _pareto_front(points: list[dict]) -> list[dict]:
    """Pareto-efficient points minimizing FBD as NFE decreases.

    A point is on the front if no other point has both lower-or-equal NFE and
    lower FBD. We report the cheapest sampling that achieves each quality level.
    """
    pts = sorted(points, key=lambda r: (r["nfe"], r["fbd"]))
    front: list[dict] = []
    best_fbd = float("inf")
    # walk from cheapest NFE upward; keep a point if it improves on the best FBD
    # seen so far at lower cost
    for p in pts:
        if p["fbd"] < best_fbd:
            front.append(p)
            best_fbd = p["fbd"]
    return front


def _front_xy(data: dict, points: list[dict]) -> list[tuple[float, float]]:
    """``(nfe, fbd)`` of the front: the driver's ``pareto_minus_fbd`` if the JSON has
    it (single source of truth), otherwise recomputed from ``points``."""
    stored = data.get("pareto_minus_fbd")
    if stored:
        return [(float(n), -float(q)) for n, q in stored]
    return [(p["nfe"], p["fbd"]) for p in _pareto_front(points)]


def _draw_series(ax, groups, styles, key: str) -> None:
    """One connected series per method for metric ``key``: error bars from
    ``<key>_std`` when present, hollow markers on classifier-free-guided points."""
    for method, rows in groups.items():
        rows = [r for r in rows if key in r]
        if not rows:
            continue
        st = styles[method]
        x, y = [r["nfe"] for r in rows], [r[key] for r in rows]
        ax.plot(x, y, color=st["color"], marker=st["marker"], markersize=4.5, linewidth=1.2,
                linestyle=st["ls"], label=st["label"], alpha=0.9, zorder=3)
        err = [r.get(f"{key}_std", 0.0) or 0.0 for r in rows]
        if any(e > 0 for e in err):
            ax.errorbar(x, y, yerr=err, fmt="none", ecolor=st["color"], elinewidth=0.9,
                        capsize=2, alpha=0.8, zorder=2)
        gx = [r["nfe"] for r in rows if r.get("guided")]
        if gx:  # white fill over the marker -> hollow = guided at sampling time
            ax.plot(gx, [r[key] for r in rows if r.get("guided")], linestyle="none",
                    marker=st["marker"], markersize=4.5, markerfacecolor="white",
                    markeredgecolor=st["color"], markeredgewidth=1.1, zorder=4)


_FLOOR_LABELS = {
    "random_real": ("Unpaired real", ":"),
    "paired_real": ("Paired real", "-."),
    "best_n_real": ("Oracle retrieval, closest {n}", "--"),
}


def _draw_mae_floors(ax, floors: dict) -> None:
    """Horizontal reference lines for the MAE panel (``data["mae_floors"]``). Labelled
    in place, at the right edge, instead of adding to the shared legend."""
    for key, (label, ls) in _FLOOR_LABELS.items():
        if key not in floors:
            continue
        y = float(floors[key])
        ax.axhline(y, color="#333333", linestyle=ls, linewidth=1.1, alpha=0.8, zorder=1)
        left = "paired_real" in floors
        ax.annotate(f"{label.format(n=floors.get('n', ''))}  {y:.2f}", xy=(0.015 if left else 0.985, y),
                    xycoords=("axes fraction", "data"), xytext=(0, 3),
                    textcoords="offset points", ha="left" if left else "right", va="bottom",
                    fontsize=8, color="#333333", bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1))


def _format_nfe_axis(ax, points: list[dict]) -> None:
    ax.set_xscale("log")
    nfes = sorted({p["nfe"] for p in points})
    if len(nfes) <= 14:  # label the budgets that were actually run
        ax.set_xticks(nfes)
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        if any(b / a < 1.3 for a, b in zip(nfes, nfes[1:])):
            ax.tick_params(axis="x", labelsize=8, labelrotation=45)
    ax.grid(True, which="both", alpha=0.25)


def plot_frontier(data: dict, out_path: str | Path, *, title: str | None = None,
                  log_fbd: bool | None = None) -> Path:
    """Render the two-panel frontier figure and save it.

    Left panel: FBD vs NFE (the headline quality-vs-cost trade-off), log-x, with the
    Pareto front as a dashed step line. Right panel: on-target MAE vs NFE
    (conditioning fidelity vs cost). Each method is a connected series with its own
    color/marker, error bars (± std over seeds) when the JSON has them, and hollow
    markers where classifier-free guidance was applied at sampling time. One shared
    legend sits under both panels. ``log_fbd=None`` switches the FBD axis to log
    automatically when it spans an order of magnitude.
    """
    points = data["points"]
    groups = _group_by_method(points)

    seen: dict[str | None, int] = {}
    styles: dict[str, dict] = {}
    for method in groups:
        base = _base(method) or method
        styles[method] = _style(method, seen.get(base, 0))
        if method == "dirichlet_ode":
            w = groups[method][0].get("cfg_weight")
            if w is not None:
                styles[method]["label"] = f"ODE, w={w:g}"
        fields = data.get("meta", {}).get("teacher_fields", {})
        if method in fields:
            w = groups[method][0].get("cfg_weight") or 1
            solver = "analytic log grid" if method.endswith("log_grid") else fields[method]
            styles[method]["label"] = f"ODE, {solver}, w={w:g}"
        if method.startswith("flow_map_"):
            label = method.removeprefix("flow_map_").replace("lmm_", "LMM / ")
            label = label.replace("endpoint_", "CE / ").replace("consistency_", "MSE / ")
            styles[method]["label"] = label.replace("bootstrap_", "Bootstrap / ")
        seen[base] = seen.get(base, 0) + 1

    fig, (ax_fbd, ax_mae) = plt.subplots(1, 2, figsize=(13, 6.3))

    # ---- left: FBD vs NFE ----
    _draw_series(ax_fbd, groups, styles, "fbd")
    front = _front_xy(data, points)
    if len(front) > 1:
        xs = [f[0] for f in front] + [max(p["nfe"] for p in points)]
        ys = [f[1] for f in front] + [front[-1][1]]
        ax_fbd.plot(xs, ys, color="black", linestyle="--", linewidth=1.2, alpha=0.6,
                    drawstyle="steps-post", zorder=1, label="Best FBD at budget")

    fbds = [p["fbd"] for p in points if p["fbd"] > 0]
    if log_fbd is None:
        log_fbd = bool(fbds) and max(fbds) / min(fbds) >= 10
    if log_fbd:
        ax_fbd.set_yscale("log")
    _format_nfe_axis(ax_fbd, points)
    ax_fbd.set_xlabel("Network passes per sequence (NFE)")
    ax_fbd.set_ylabel("FBD to full reference  ↓")
    ax_fbd.set_title("Distributional similarity")

    # ---- right: on-target MAE vs NFE ----
    if any("on_target_mae" in r for r in points):
        _draw_series(ax_mae, groups, styles, "on_target_mae")
        if data.get("mae_floors"):
            _draw_mae_floors(ax_mae, data["mae_floors"])
        _format_nfe_axis(ax_mae, points)
        ax_mae.set_xlabel("Network passes per sequence (NFE)")
        ax_mae.set_ylabel("Oracle MAE  ↓")
        ax_mae.set_title("Error against requested activities")
    else:
        ax_mae.axis("off")
        ax_mae.text(0.5, 0.5, "no on-target MAE in data\n(unconditional run)",
                    ha="center", va="center", fontsize=11, color="#888888")

    # ---- shared legend + title ----
    handles, labels = ax_fbd.get_legend_handles_labels()
    if any(p.get("guided") for p in points):
        handles.append(Line2D([], [], linestyle="none", marker="o", markerfacecolor="white",
                              markeredgecolor="#444444", markeredgewidth=1.6,
                              label="Hollow markers show runtime CFG"))
        labels.append(handles[-1].get_label())
    ncol = min(len(handles), 4)
    legend_rows = -(-len(handles) // ncol)
    fig.legend(handles, labels, loc="lower center", ncol=ncol, frameon=False, fontsize=9)

    n_seeds = max((p.get("n_seeds", 1) for p in points), default=1)
    meta = data.get("meta", {})
    mode = meta.get("cond_mode")
    condition = "Held-out activity pairs" if mode == "real" else (
        f"Fixed target {meta.get('target')}" if mode == "target" else "Sampling frontier")
    split = "  •  validation" if meta.get("split") == "val" else ""
    suptitle = title or f"Enhancer flow  •  {condition}{split}"
    if n_seeds > 1:
        suptitle += f"\nMean ± SD across {n_seeds} sampling seeds"
    fig.suptitle(suptitle, fontsize=13)
    fig.tight_layout(rect=(0, 0.04 + 0.04 * legend_rows, 1, 0.95 if n_seeds > 1 else 0.96))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _demo_data() -> dict:
    """Synthetic but realistic-shaped frontier so the plotter can be exercised
    without a trained model. Mirrors the qualitative story we expect: the ODE
    degrades as NFE drops, distillation gives one good 1-step point, and the flow
    map holds quality down to 1-2 steps (a guided variant pays 2 NFE per jump)."""
    pts = []

    def add(method, nfe, fbd, mae, guided=False):
        pts.append({"method": method, "nfe": nfe, "steps": nfe // 2 if guided else nfe,
                    "fbd": fbd, "fbd_std": 0.04 * fbd, "on_target_mae": mae,
                    "on_target_mae_std": 0.03 * mae, "guided": guided, "n_seeds": 3,
                    "wall_s": nfe * 0.01})

    for nfe, fbd, mae in [(100, 0.42, 0.21), (50, 0.45, 0.22), (20, 0.55, 0.24),
                          (10, 0.78, 0.29), (5, 1.30, 0.38), (2, 2.40, 0.55)]:
        add("dirichlet_ode", nfe, fbd, mae)
    add("distilled_1step", 1, 0.95, 0.33)
    for nfe, fbd, mae in [(1, 0.61, 0.27), (2, 0.52, 0.25), (4, 0.47, 0.23)]:
        add("flow_map_endpoint", nfe, fbd, mae)
    for nfe, fbd, mae in [(2, 0.70, 0.26), (4, 0.58, 0.22), (8, 0.51, 0.20)]:
        add("flow_map_velocity", nfe, fbd, mae, guided=True)
    return {"points": pts}


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot the NFE-vs-quality frontier.")
    ap.add_argument("--in", dest="in_path", default=None, help="frontier JSON path")
    ap.add_argument("--out", default="frontier.png", help="output image path")
    ap.add_argument("--title", default=None)
    ap.add_argument("--log_fbd", action="store_true",
                    help="force a log FBD axis (default: automatic when FBD spans >=10x)")
    ap.add_argument("--demo", action="store_true",
                    help="use built-in synthetic data (no JSON needed)")
    a = ap.parse_args()

    if a.demo:
        data = _demo_data()
    elif a.in_path:
        data = json.loads(Path(a.in_path).read_text())
    else:
        ap.error("provide --in PATH or --demo")

    out = plot_frontier(data, a.out, title=a.title, log_fbd=True if a.log_fbd else None)
    n = len(data["points"])
    methods = sorted({p["method"] for p in data["points"]})
    print(f"[plot] wrote {out}  ({n} points across {len(methods)} methods: "
          f"{', '.join(methods)})")


if __name__ == "__main__":
    main()
