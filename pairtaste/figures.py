"""Plain, flat figures: the picks-to-accuracy curve and before/after ranking grids."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
PERSONAL = "#257de0"   # categorical slot 1
TUNED = "#f47230"      # slot 2
POPULATION = "#00b894"  # slot 3
BASELINE = "#8c8c8c"


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _label(ax, x, y, text, color=TEXT, dy=0) -> None:
    ax.annotate(text, (x, y), xytext=(16, dy), textcoords="offset points", va="center",
                fontsize=9, color=color, annotation_clip=False)


def experiment_curve(exp: dict, out: Path) -> Path:
    """Mean accuracy over raters against picks, with 95% intervals over raters."""
    s = exp["summary"]
    ns = [str(n) for n in exp["protocol"]["picks"]]
    x = np.arange(len(ns))
    labels = [n if n != "all" else f"all\n({exp['dataset']['all_picks_mean']:,.0f})" for n in ns]
    fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=150)
    _style(ax)

    def flat(key, color, style, text, band=False):
        row = s[key]["0"]
        if band:
            ax.axhspan(100 * row["ci95"][0], 100 * row["ci95"][1], color=color, alpha=0.12, lw=0)
        ax.axhline(100 * row["mean"], color=color, lw=1.6, ls=style)
        _label(ax, x[-1], 100 * row["mean"], f"{text} {100 * row['mean']:.1f}%")

    flat("consensus_oracle", BASELINE, ":", "other raters' average ranking (oracle)")
    flat("population", POPULATION, "-", "crowd model, 0 of your picks", band=True)
    tuned_gap = 100 * max(abs(s["finetuned"][n]["mean"] - s["population"]["0"]["mean"]) for n in ns)
    ax.annotate(f"crowd model + your picks: within {tuned_gap:.1f} points of the crowd at every n",
                (x[4], 100 * s["population"]["0"]["mean"]), xytext=(0, 11),
                textcoords="offset points", ha="center", va="bottom", fontsize=8.5, color=TEXT)
    flat("generic", BASELINE, "--", "generic aesthetic score")
    ax.axhline(50, color="#bbbbbb", lw=1.2, ls=":")
    _label(ax, x[-1], 50, "chance 50%", MUTED)
    for key, color, text in (("personal", PERSONAL, "your picks only"),
                             ("finetuned", TUNED, "crowd model + your picks")):
        mean = np.array([100 * s[key][n]["mean"] for n in ns])
        lo = np.array([100 * s[key][n]["ci95"][0] for n in ns])
        hi = np.array([100 * s[key][n]["ci95"][1] for n in ns])
        ax.fill_between(x, lo, hi, color=color, alpha=0.15, lw=0)
        ax.plot(x, mean, color=color, lw=2, marker="o", ms=5, label=text)
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.3, len(ns) - 0.6)
    ax.set_ylim(45, 90)
    ax.set_yticks(range(45, 91, 5), [f"{v}%" for v in range(45, 91, 5)])
    ax.set_xlabel("picks from this one rater used for training", color=MUTED, fontsize=10)
    ax.set_ylabel("held-out picks predicted correctly", color=MUTED, fontsize=10)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    raters, seeds = exp["dataset"]["raters"], len(exp["protocol"]["split_seeds"])
    ax.set_title(f"Predicting which of two images a person prefers (HPDv2, {raters} raters x "
                 f"{seeds} splits)\nbands: 95% interval over raters", loc="left", fontsize=11,
                 color=TEXT)
    fig.subplots_adjust(right=0.64, left=0.09, bottom=0.14, top=0.86)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def ranking_grid(rows: list[list[Path]], row_titles: list[str], captions: list[list[str]],
                 title: str, out: Path, footnote: str = "") -> Path:
    """One row of thumbnails per ranking, best on the left, a short caption under each."""
    import textwrap

    n_cols = max(len(r) for r in rows)
    title = "\n".join(textwrap.wrap(title, 120))
    head = 0.35 + 0.22 * (title.count("\n") + 1)
    height = 1.75 * len(rows) + head + 0.35
    fig = plt.figure(figsize=(1.45 * n_cols, height), dpi=150)
    gs = fig.add_gridspec(len(rows), n_cols, left=0.02, right=0.98, top=1 - head / height,
                          bottom=0.4 / height, hspace=0.42, wspace=0.08)
    for i, (paths, row_title) in enumerate(zip(rows, row_titles)):
        for j, path in enumerate(paths):
            ax = fig.add_subplot(gs[i, j])
            ax.imshow(Image.open(path).convert("RGB"))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#cccccc")
            ax.set_xlabel(captions[i][j], fontsize=7.5, color=MUTED, labelpad=2)
            if j == 0:
                ax.set_title(row_title, loc="left", fontsize=9.5, color=TEXT, pad=4)
    fig.suptitle(title, x=0.02, y=1 - 0.12 / height, ha="left", va="top", fontsize=11, color=TEXT)
    if footnote:
        fig.text(0.02, 0.08 / height, footnote, fontsize=7.5, color=MUTED)
    out.parent.mkdir(parents=True, exist_ok=True)
    jpeg = out.suffix.lower() in (".jpg", ".jpeg")  # thumbnails of photos are far smaller as JPEG
    fig.savefig(out, pil_kwargs={"quality": 90} if jpeg else None)
    plt.close(fig)
    return out


def picks_curve(curve: dict, out: Path) -> Path:
    """Held-out accuracy on one person's own picks as training picks grow."""
    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=150)
    _style(ax)
    ks = np.array(curve["train_sizes"])
    crowd = curve.get("crowd")
    near = crowd is not None and abs(100 * crowd - 50) < 4  # keep the two labels apart
    if crowd is not None:
        ax.axhline(100 * crowd, color=POPULATION, lw=1.6)
        _label(ax, ks[-1], 100 * crowd, f"crowd model {100 * crowd:.0f}%",
               dy=7 if near and crowd >= 0.5 else (-7 if near else 0))
    ax.axhline(50, color="#bbbbbb", lw=1.2, ls=":")
    _label(ax, ks[-1], 50, "chance 50%", MUTED, dy=-7 if near and crowd >= 0.5 else (7 if near else 0))
    for key, color, text in (("personal", PERSONAL, "your picks only"),
                             ("finetuned", TUNED, "crowd model + your picks")):
        if key not in curve:
            continue
        mean, sd = np.array(curve[key]["mean"]), np.array(curve[key]["sd"])
        ax.fill_between(ks, 100 * (mean - sd), 100 * (mean + sd), color=color, alpha=0.15, lw=0)
        ax.plot(ks, 100 * mean, color=color, lw=2, marker="o", ms=4, label=text)
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
    ax.set_xlabel("your picks used for training", color=MUTED, fontsize=10)
    ax.set_ylabel("your held-out picks predicted", color=MUTED, fontsize=10)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.set_title(f"{curve['picks']} picks, {curve['held_out']} held out each time, "
                 f"{curve['repeats']} random splits (band: 1 SD)", loc="left", fontsize=10,
                 color=TEXT)
    fig.subplots_adjust(right=0.78)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
