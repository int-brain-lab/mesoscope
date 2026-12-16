"""Render the matched-cohort regional PETH matrices."""
from iblatlas.regions import BrainRegions
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from build_report_v7 import FIGURES, REPORT, figure_tex
from plotstyle import NATURE_DOUBLE_COL_IN, panel_label, save_with_caption
from regional_peth import CENTERS, EDGES, EVENTS, TITLES


def plot(table, *, responsive_only=False):
    regions = table["region"].drop_duplicates().tolist()
    atlas = BrainRegions()
    label_colors = atlas.get(atlas.acronym2id(regions))["rgb"] / 255
    fig, axes = plt.subplots(2, 3, figsize=(NATURE_DOUBLE_COL_IN, 8.6))
    fig.subplots_adjust(left=0.12, right=0.86, bottom=0.07, top=0.94, hspace=0.25, wspace=0.12)
    cmap = plt.get_cmap("Greys").copy()
    cmap.set_bad("#d6d6d6")
    for row, (modality, title, units) in enumerate((
        ("meso", "Mesoscope", "Activity / full-trace 99th percentile"),
        ("bwm", "Brain-Wide Map", "Firing rate (spikes/s)"),
    )):
        data = table.loc[table.modality.eq(modality)]
        low, high = data.activity.quantile([0.02, 0.98])
        norm = Normalize(low, high)
        for col, (event, event_title) in enumerate(zip(EVENTS, TITLES)):
            ax = axes[row, col]
            matrix = data.loc[data.event.eq(event)].pivot(index="region", columns="time", values="activity")
            matrix = matrix.reindex(index=regions, columns=CENTERS)
            image = ax.imshow(matrix, extent=(EDGES[0], EDGES[-1], len(regions) - 0.5, -0.5),
                              aspect="auto", origin="upper", interpolation="nearest", cmap=cmap, norm=norm)
            ax.axvline(0, color="#dd8051", linestyle="--", linewidth=0.7)
            ax.set_title(event_title, pad=4)
            ax.set_xticks([-1, 0, 1])
            ax.set_yticks(np.arange(len(regions)), regions if col == 0 else [])
            if col == 0:
                for label, color in zip(ax.get_yticklabels(), label_colors):
                    label.set_color(color)
            ax.tick_params(axis="y", length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            panel_label(ax, chr(ord("a") + row * 3 + col), x=-0.015, y=1.01)
        middle = axes[row, 1].get_position()
        heading = f"{title} (responsive neurons only)" if responsive_only else title
        fig.text((middle.x0 + middle.x1) / 2, middle.y1 + 0.037, heading,
                 ha="center", fontweight="bold", fontsize=9)
        cax = fig.add_axes([0.885, middle.y0 + 0.065, 0.013, middle.height - 0.13])
        fig.colorbar(image, cax=cax, label=units, extend="both")
    fig.supxlabel("Time from event onset (s)", y=0.023, fontsize=7)

    if responsive_only:
        destination = REPORT / "figures" / "regional_peth_responsive"
        fig.savefig(destination.with_suffix(".pdf"))
        fig.savefig(destination.with_suffix(".png"), dpi=300)
        plt.close(fig)
        return

    stem = FIGURES["regional_peth"]
    panels, _, _ = save_with_caption(
        fig, stem, [],
        "regional_peth",
        "Regional population activity aligned to stimulus onset, first wheel movement and feedback. "
        "Each neuron's activity is averaged over all report-retained trials with full event-window "
        "coverage, then averaged with equal weight across neurons in each Beryl region. "
        "Mesoscope activity is normalized per neuron by the 99th percentile of its full deconvolved "
        "trace and averaged within 100 ms bins using linear interpolation. BWM values are mean spike rates in the same "
        "bins. Within each modality, the three panels share colour limits set at the 2nd and 98th "
        "percentiles of plotted activity. Region labels use Allen atlas colours. Dashed lines mark event onset.",
        compile_pdf=False, bbox_inches=None,
    )
    destination = REPORT / "figures" / "regional_peth"
    destination.with_suffix(".pdf").write_bytes(panels.read_bytes())
    destination.with_suffix(".tex").write_text(figure_tex("regional_peth", stem), encoding="utf-8")
    fig.savefig(destination.with_suffix(".png"), dpi=300)
    plt.close(fig)
