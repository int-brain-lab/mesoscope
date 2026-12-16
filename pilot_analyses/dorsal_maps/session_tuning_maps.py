"""Plot signed, significant single-neuron tuning for mesoscope sessions."""
import argparse

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import pandas as pd

from build_report_v7 import REPORT
from common import ALPHA, OUT
from conditional_tuning import UNSTRATIFIED_ALPHA, load_conditional_tuning, tuning_calls
from decode_v2 import BINARY, OUT_V2
from maps import outline
from plotstyle import CHOICE_COLORS, FEEDBACK_COLORS, style_axes


PANELS = {
    "stim": ("Stimulus side", ("Left", "Right"), ("tab:red", "tab:blue")),
    "choice": ("Choice", ("CW", "CCW"), (CHOICE_COLORS[1], CHOICE_COLORS[-1])),
    "feedback": ("Feedback", ("Rewarded", "Unrewarded"), (FEEDBACK_COLORS[1], FEEDBACK_COLORS[0])),
    "wheel_trial": ("Trial-specific wheel speed", ("Positive", "Negative"), ("tab:red", "tab:blue")),
}


def plot_target(ax, units, target, *, xlim, ylim, show_x, show_y):
    _, labels, colors = PANELS[target]
    called = tuning_calls(units, target).eq(True)
    effect = units[f"effect_{target}"]
    if not effect[called].notna().all() or effect[called].eq(0).any():
        raise ValueError(f"Significant {target} calls must have a nonzero signed effect.")
    ax.scatter(units.x, units.y, s=2, color="0.38", alpha=0.15, linewidths=0, zorder=2)
    outline(ax)
    handles = []
    marker_size = 5 if target in BINARY else 3.5
    for keep, color, label in zip((called & effect.gt(0), called & effect.lt(0)), colors, labels):
        ax.scatter(units.loc[keep, "x"], units.loc[keep, "y"], s=marker_size, color=color, alpha=0.75,
                   linewidths=0, zorder=4)
        handles.append(Line2D([], [], marker="o", linestyle="none", markersize=3.5, color=color,
                              label=f"{label} ({keep.sum():,})"))
    ax.set(xlim=xlim, ylim=ylim, aspect="equal")
    style_axes(ax)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    ax.tick_params(labelsize=7, bottom=show_x, labelbottom=show_x, left=show_y, labelleft=show_y)
    if show_x:
        ax.set_xlabel("ML (mm)", fontsize=8, labelpad=1)
    if show_y:
        ax.set_ylabel("AP (mm)", fontsize=8)
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.23 if show_x else -0.07),
              ncol=2, frameon=False, handletextpad=0.1, columnspacing=0.75, borderaxespad=0,
              fontsize=6.5)


def plot(session, *other_sessions):
    sessions = (session, *other_sessions)
    subjects = pd.read_csv(OUT / "session_subjects.csv").query('modality == "meso"').set_index("session")
    subject = subjects.loc[list(sessions), "subject"].unique().item()
    units = load_conditional_tuning("meso", targets=tuple(PANELS), sessions=sessions, include_effects=True)
    padding = 0.10
    xlim = (units.x.min() - padding, units.x.max() + padding)
    ylim = (units.y.min() - padding, units.y.max() + padding)

    if other_sessions:
        scores = pd.read_csv(OUT_V2 / "fov_decoder_maps" / subject / "fov_decoder_scores.csv",
                             usecols=["session_path", "session"]).drop_duplicates("session").set_index("session")
        dates = scores.session_path.str.split("/").str[1]
    height = 2.1 * len(sessions) + 1.30
    fig, axes = plt.subplots(len(sessions), len(PANELS), figsize=(9.6, height), squeeze=False)
    fig.subplots_adjust(left=0.16 if other_sessions else 0.085, right=0.98, top=1 - 0.62 / height,
                        bottom=0.91 / height, hspace=0.27, wspace=0.22)
    for row, sid in enumerate(sessions):
        selected = units.loc[units.session.eq(sid)]
        for col, target in enumerate(PANELS):
            ax = axes[row, col]
            plot_target(ax, selected, target, xlim=xlim, ylim=ylim,
                        show_x=row == len(sessions) - 1, show_y=col == 0)
            if row == 0:
                ax.set_title(PANELS[target][0].replace(" wheel speed", "\nwheel speed"), fontsize=9)
        if other_sessions:
            pos = axes[row, 0].get_position()
            fig.text(0.018, (pos.y0 + pos.y1) / 2, f"{dates.loc[sid]}\n{sid[:8]}\n{len(selected):,} neurons",
                     va="center", fontsize=8)

    title = f"{subject} · Single-neuron tuning" if other_sessions else f"{subject} · {session[:8]}   |   {len(units):,} neurons"
    fig.suptitle(title, y=1 - 0.1 / height, fontweight="bold", fontsize=12)
    fig.text(0.5, 0.055 / height,
             f"Gray dots show all neurons. Binary targets require ccU p < {ALPHA:g} and unstratified U p < {UNSTRATIFIED_ALPHA:g}.\n"
             f"Trial-specific wheel speed uses conditional-null p < {ALPHA:g}.", ha="center", va="bottom", fontsize=6)
    suffix = "_".join(sid[:8] for sid in sessions)
    destination = REPORT / "figures" / "session_tuning_maps" / f"{subject}_{suffix}"
    destination.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination / "dorsal_tuning.pdf")
    with (destination / "dorsal_tuning.png").open("wb") as png:
        fig.savefig(png, format="png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", nargs="+", help="Matched mesoscope session UUIDs in figure row order")
    args = parser.parse_args()
    plot(*args.sessions)
