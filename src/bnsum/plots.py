"""Static (print) figures for the manuscript; vector PDF, fonts embedded.

Colour: three categorical slots validated for all-pair colour-vision-deficiency
separation (blue, orange, aqua) in a fixed order, one per corpus (or per
outlet in BN-only figures); sequential magnitudes use a single-hue ramp.
Every multi-series figure carries a legend; text stays in neutral ink.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def _save(fig, path: str):
    fig.savefig(path)
    if path.endswith(".pdf"):
        fig.savefig(path[:-4] + ".png", dpi=600)
    plt.close(fig)


def year_source_bars(df: pd.DataFrame, path: str, year_col="year", source_col="source", order: Optional[List[str]] = None):
    t = df.groupby([year_col, source_col]).size().unstack(fill_value=0).sort_index()
    order = order or list(t.columns)
    t = t[[c for c in order if c in t.columns]]
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    x = np.arange(len(t))
    w = 0.8 / len(t.columns)
    for i, c in enumerate(t.columns):
        ax.bar(x + (i - (len(t.columns) - 1) / 2) * w, t[c].values / 1e3, width=w * 0.92, color=SERIES[i % 3],
               label=str(c), edgecolor="white", linewidth=0.5)
    ax.set_xticks(x, [str(int(y)) for y in t.index])
    ax.set_ylabel("Articles (thousands)")
    ax.legend(ncol=len(t.columns), loc="upper left", bbox_to_anchor=(0, 1.15))
    _save(fig, path)


def length_distributions(frames: Dict[str, pd.DataFrame], path: str):
    """Two panels: article and summary length (syllables), log-x density.

    Bins are aligned to integer lengths (no empty "comb" bins at short lengths)
    and the shared legend sits above the panels so it never covers the data.
    """
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.6))
    for ax, col, lab in ((axes[0], "article_syllables", "Article length (syllables, log)"),
                         (axes[1], "summary_syllables", "Summary length (syllables, log)")):
        allv = np.concatenate([np.asarray(f[col].values) for f in frames.values()])
        allv = allv[allv > 0]
        lo, hi = max(1, np.percentile(allv, 0.5)), np.percentile(allv, 99.5)
        bins = np.unique(np.round(np.logspace(np.log10(lo), np.log10(hi), 50))) + 0.5
        for i, (name, f) in enumerate(frames.items()):
            v = np.asarray(f[col].values)
            ax.hist(v[v > 0], bins=bins, density=True, histtype="step", linewidth=1.6, color=SERIES[i], label=name)
        ax.set_xscale("log")
        ticks = [t for t in (5, 10, 20, 30, 50, 100, 200, 500, 1000, 2000, 5000, 10000) if bins[0] <= t <= bins[-1]]
        if len(ticks) > 6:
            ticks = ticks[::2]
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(lab)
        ax.set_ylabel("Density")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), bbox_to_anchor=(0.5, 1.0), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    _save(fig, path)


def coverage_density_grid(frames: Dict[str, pd.DataFrame], path: str, max_points: int = 200000):
    """Grusky-style 2D density of extractive coverage (x) vs. log density (y)."""
    fig, axes = plt.subplots(1, len(frames), figsize=(2.15 * len(frames), 2.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (name, f) in zip(axes, frames.items()):
        g = f[["coverage", "density"]].dropna()
        if len(g) > max_points:
            g = g.sample(max_points, random_state=0)
        ax.hist2d(g["coverage"], np.log2(g["density"].clip(lower=0.25)), bins=40,
                  range=[[0, 1], [-2, 6]], cmap="Blues", cmin=1)
        ax.set_title(name, fontsize=8.5, color=INK)
        ax.set_xlabel("Coverage")
        ax.grid(False)
    axes[0].set_ylabel("Density (log$_2$)")
    fig.tight_layout()
    _save(fig, path)


def novel_ngrams(summaries: Dict[str, Dict[str, float]], path: str):
    """Mean % novel n-grams (n=1..4) per corpus; grouped bars."""
    names = list(summaries)
    ns = [1, 2, 3, 4]
    fig, ax = plt.subplots(figsize=(3.2, 2.3))
    w = 0.8 / len(names)
    for i, nm in enumerate(names):
        vals = [summaries[nm][f"novel_{n}gram"] for n in ns]
        ax.bar(np.arange(4) + (i - (len(names) - 1) / 2) * w, vals, width=w * 0.92, color=SERIES[i], label=nm,
               edgecolor="white", linewidth=0.5)
    ax.set_xticks(np.arange(4), [f"{n}-gram" for n in ns])
    ax.set_ylabel("Novel n-grams in summary (%)")
    ax.legend(fontsize=7, loc="upper left")
    _save(fig, path)


def oracle_positions(frames: Dict[str, pd.DataFrame], path: str, max_pos: int = 10):
    """Share of oracle-selected sentences by position (lead bias)."""
    fig, ax = plt.subplots(figsize=(3.2, 2.3))
    for i, (name, lo) in enumerate(frames.items()):
        p = lo["oracle_first_pos"].dropna().astype(int).clip(upper=max_pos)
        share = p.value_counts(normalize=True).reindex(range(max_pos + 1), fill_value=0)
        ax.plot(share.index + 1, 100 * share.values, marker="o", markersize=4, linewidth=2, color=SERIES[i], label=name)
    ax.set_xticks(range(1, max_pos + 2), [str(i) for i in range(1, max_pos + 1)] + [f">{max_pos}"])
    ax.set_xlabel("Position of first oracle sentence")
    ax.set_ylabel("Pairs (%)")
    ax.legend(fontsize=7)
    _save(fig, path)


def funnel_chart(funnel: pd.DataFrame, path: str):
    f = funnel[funnel["removed"] > 0]
    fig, ax = plt.subplots(figsize=(4.2, 0.28 * len(f) + 0.8))
    y = np.arange(len(f))[::-1]
    ax.barh(y, f["removed"].values / 1e3, color=SERIES[0], height=0.6)
    ax.set_yticks(y, [s.replace("_", " ") for s in f["step"]])
    ax.set_xlabel("Records removed (thousands)")
    for yi, v in zip(y, f["removed"].values):
        ax.text(v / 1e3, yi, f" {v:,}", va="center", fontsize=7, color=INK2)
    _save(fig, path)


def score_by_bucket(df: pd.DataFrame, path: str, bucket_col: str, score_col: str, system_col: str = "system",
                    xlabel: str = "", ylabel: str = "ROUGE-2 F1"):
    """Mean score per bucket for up to three systems (robustness, E6)."""
    fig, ax = plt.subplots(figsize=(3.2, 2.3))
    systems = list(df[system_col].unique())[:3]
    for i, s in enumerate(systems):
        g = df[df[system_col] == s].groupby(bucket_col)[score_col].mean()
        lab = [str(int(x)) if isinstance(x, (int, float)) and float(x).is_integer() else str(x) for x in g.index]
        ax.plot(lab, g.values, marker="o", markersize=4, linewidth=2, color=SERIES[i], label=s)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.legend(fontsize=7, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.08))
    _save(fig, path)


def learning_curve(points: pd.DataFrame, path: str, x="fraction", y="rouge2", system_col="system"):
    fig, ax = plt.subplots(figsize=(3.2, 2.3))
    for i, (s, g) in enumerate(points.groupby(system_col)):
        g = g.sort_values(x)
        ax.plot(100 * g[x], g[y], marker="o", markersize=4, linewidth=2, color=SERIES[i % 3], label=s)
    ax.set_xscale("log")
    ax.set_xlabel("Training data used (%)")
    ax.set_ylabel("ROUGE-2 F1")
    ax.legend(fontsize=7)
    _save(fig, path)
