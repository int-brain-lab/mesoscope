"""Summarize decoding across the first 19 canonical SP058 sessions."""

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from matplotlib.dates import DateFormatter, DayLocator
from matplotlib import patheffects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from decode_v2 import BINARY, OUT_V2, TARGETS
from maps import outline
from maps_v2 import CHANCE, REPORT_CMAP, REPORT_FIGURES, TITLE
from plotstyle import CHOICE_COLORS, FEEDBACK_COLORS, style_axes
from randomization_figure import CONTRAST_CMAP


SUBJECT = "SP058"
N_SESSIONS = 19
WHEEL_COLOR = "#176995"
COLORS = {"stim": CONTRAST_CMAP(0.0), "choice": CHOICE_COLORS[-1],
          "feedback": FEEDBACK_COLORS[1], "wheel": WHEEL_COLOR, "wheel_trial": WHEEL_COLOR}
LABELS = {"stim": "Stimulus side", "choice": "Choice", "feedback": "Feedback",
          "wheel": "Wheel speed", "wheel_trial": "Trial-specific"}


def load_repeated_scores(cache):
    scores = pd.read_csv(cache / "fov_decoder_scores.csv")
    sessions = scores[["session", "session_path"]].drop_duplicates().sort_values("session_path").head(N_SESSIONS)
    if len(sessions) != N_SESSIONS:
        raise ValueError(f"Expected {N_SESSIONS} canonical sessions")
    ref = None
    perimeters = []
    for session in sessions.session:
        with np.load(cache / f"{session}_geometry.npz") as geometry:
            fields = geometry["fovs"]
            outlines = geometry["outlines"]
        centres = outlines.mean(axis=1)
        if ref is None:
            ref, ref_fields = centres, fields
        row, col = linear_sum_assignment(cdist(ref, centres))
        if len(fields) != len(ref_fields) or not np.array_equal(ref_fields[row], fields[col]):
            raise ValueError(f"FOV identities differ from the first session for {session}")
        perimeters.append(outlines[col])

    selected = scores.loc[scores.session.isin(sessions.session)].copy()
    selected["date"] = pd.to_datetime(selected.session_path.str.split("/").str[1])
    expected = pd.MultiIndex.from_product([sessions.session, ref_fields, TARGETS],
                                          names=["session", "fov", "target"])
    actual = pd.MultiIndex.from_frame(selected[["session", "fov", "target"]])
    if not actual.is_unique or not actual.sort_values().equals(expected.sort_values()):
        raise ValueError("Incomplete or duplicate scores in the repeated FOVs")
    return selected.sort_values("date"), ref_fields, np.mean(perimeters, axis=0)


def plot_field(field, selected, summary, dates, limits):
    selected = selected.sort_values("date")
    fig, axes = plt.subplots(2, 2, sharey="row", figsize=(8.4, 4.9),
                             gridspec_kw={"width_ratios": [1, 2.9]})
    fig.subplots_adjust(left=0.1, right=0.98, bottom=0.12, top=0.83, hspace=0.46, wspace=0.19)
    for row, (targets, unit, chance) in enumerate(((BINARY, "ROC-AUC", 0.5),
                                                 (TARGETS[len(BINARY):], "Held-out $R^2$", 0))):
        mean_ax, time_ax = axes[row]
        for ax in (mean_ax, time_ax):
            ax.axhline(chance, lw=0.75, ls=":", color="0.60", zorder=0)
            ax.set_ylim(*limits[row])
            style_axes(ax, categorical_x=True, max_yticks=4)
        mean_ax.set_ylabel(unit)
        mean_ax.set_xticks(range(len(targets)), [LABELS[t] for t in targets], fontsize=8)
        mean_ax.set_xlim(-0.5, len(targets) - 0.5)
        time_ax.xaxis.set_major_locator(DayLocator(interval=7))
        time_ax.xaxis.set_major_formatter(DateFormatter("%d %b"))
        time_ax.set_xlim(dates[0] - pd.Timedelta(days=1), dates[1] + pd.Timedelta(days=1))
        for i, target in enumerate(targets):
            entry = summary.loc[target]
            trial = target == "wheel_trial"
            marker = "s" if trial else "o"
            face = "white" if trial else COLORS[target]
            mean_ax.errorbar(i, entry["mean"], yerr=entry["sem"], color=COLORS[target],
                             marker=marker, markerfacecolor=face, ls="none", capsize=3, markersize=3.5)
            label = mean_ax.get_xticklabels()[i]
            label.set_color(COLORS[target])
            trajectory = selected.loc[selected.target.eq(target)]
            time_ax.plot(trajectory.date, trajectory.score, color=COLORS[target], lw=1.3,
                         linestyle="--" if trial else "-", marker=marker,
                         markerfacecolor=face, markersize=3.5)
    axes[0, 0].set_title("Session mean ± SEM", fontsize=10)
    axes[0, 1].set_title("Score by date", fontsize=10)
    fig.suptitle(f"{SUBJECT} · {field}", fontsize=14, fontweight="bold", y=0.975)
    fig.text(0.5, 0.90, f"{N_SESSIONS} canonical sessions", ha="center", fontsize=9)
    return fig


def plot_mean_map(fields, outlines, summary, destination):
    """Map FOV means and show them with session SEMs below each map."""
    targets = (*BINARY, "wheel_trial")
    fig = plt.figure(figsize=(9.3, 5.25))
    grid = fig.add_gridspec(3, len(targets), height_ratios=[1, 0.035, 0.53], hspace=0.55,
                           left=0.08, right=0.98, bottom=0.10, top=0.84, wspace=0.32)
    cmap = plt.get_cmap(REPORT_CMAP)
    left, bottom = outlines.min(axis=(0, 1)) - 0.12
    right, top = outlines.max(axis=(0, 1)) + 0.12
    centres = outlines.mean(axis=1)
    numbers = [field.split("_")[-1] for field in fields]
    for i, target in enumerate(targets):
        stats = summary.xs(target, level="target").reindex(fields)
        values = stats["mean"].to_numpy()
        sem = stats["sem"].to_numpy()
        norm = Normalize(values.min(), values.max())
        colors = cmap(norm(values))
        unit = "ROC-AUC" if target in BINARY else "Held-out $R^2$"
        ax = fig.add_subplot(grid[0, i])
        ax.add_collection(PolyCollection(outlines, facecolors=colors,
                                         edgecolors="0.25", linewidths=0.5, zorder=2))
        outline(ax)
        for number, (x, y) in zip(numbers, centres):
            ax.text(x, y, number, ha="center", va="center",
                    fontsize=8, fontweight="bold", color="white", zorder=4,
                    path_effects=[patheffects.withStroke(linewidth=2, foreground="0.12")])
        ax.set(xlim=(left, right), ylim=(bottom, top), aspect="equal")
        ax.set_title(TITLE[target], fontsize=9)
        ax.set_xticks([1, 2, 3])
        ax.set_yticks([-3, -2, -1])
        ax.tick_params(labelsize=7, labelleft=i == 0, left=i == 0)
        style_axes(ax, categorical_x=True, categorical_y=True)
        if i == 0:
            ax.set_ylabel("AP (mm)", fontsize=8)
        ax.set_xlabel("ML (mm)", fontsize=8, labelpad=1)
        bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_subplot(grid[1, i]),
                           orientation="horizontal", ticks=[norm.vmin, norm.vmax], format="%.2f")
        bar.ax.tick_params(labelsize=7)
        ax_scores = fig.add_subplot(grid[2, i])
        chance = CHANCE[target]
        ax_scores.bar(numbers, values - chance, bottom=chance, yerr=sem, color=colors,
                      width=0.72, error_kw={"capsize": 2, "elinewidth": 0.75, "capthick": 0.75})
        ax_scores.axhline(chance, color="0.60", linewidth=0.65, zorder=0)
        style_axes(ax_scores, categorical_x=True, max_yticks=3)
        if target in BINARY:
            ax_scores.set_ylim(0.48, 1)
            ax_scores.set_yticks([0.50, 0.75, 1.00])
        else:
            high = np.max(values + sem)
            ax_scores.set_ylim(-0.06 * high, 1.12 * high)
        ax_scores.set(xlabel="FOV", ylabel=unit)
        ax_scores.xaxis.label.set_size(8)
        ax_scores.yaxis.label.set_size(8)
        ax_scores.tick_params(labelsize=7)
    fig.suptitle(f"{SUBJECT} · Mean decoder score by FOV", y=0.98, fontsize=13, fontweight="bold")
    fig.text(0.5, 0.92, f"Mean ± SEM across {N_SESSIONS} canonical sessions", ha="center", fontsize=9)
    fig.savefig(destination / "repeated_fov_mean_map.pdf")
    with (destination / "repeated_fov_mean_map.png").open("wb") as png:
        fig.savefig(png, format="png", dpi=300)
    plt.close(fig)


def main():
    cache = OUT_V2 / "fov_decoder_maps" / SUBJECT
    destination = REPORT_FIGURES / "fov_decoder_maps" / SUBJECT / "repeated_fovs"
    scores, fields, outlines = load_repeated_scores(cache)
    dates = (scores.date.min(), scores.date.max())
    summary = scores.groupby(["fov", "target"]).score.agg(mean="mean", sem="sem", n="count")
    limits = []
    for targets, chance in ((BINARY, 0.5), (TARGETS[len(BINARY):], 0)):
        values = scores.loc[scores.target.isin(targets), "score"]
        lo, hi = min(values.min(), chance), max(values.max(), chance)
        margin = 0.05 * (hi - lo)
        limits.append((lo - margin, hi + margin))
    destination.mkdir(parents=True, exist_ok=True)
    with PdfPages(destination / "repeated_fov_decoder_scores.pdf") as pdf:
        for field in fields:
            fig = plot_field(field, scores.loc[scores.fov.eq(field)], summary.loc[field], dates, limits)
            pdf.savefig(fig)
            fig.savefig(destination / f"{field}_decoder_scores.png", dpi=300)
            plt.close(fig)
    plot_mean_map(fields, outlines, summary, destination)
    summary.to_csv(cache / "repeated_fov_decoder_summary.csv")


if __name__ == "__main__":
    main()
