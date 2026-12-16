"""Draw SP058's neuron-session observations on a slide-sized dorsal map."""

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from decode_v2 import MIN_TRIALS, OUT_V2, excluded_sessions
from dorsal_summary_slide import MAP_HEIGHT_IN, cortical_outline
from maps import XLIM, YLIM
from maps_v2 import REPORT_FIGURES, SUBJ


BIN_MM = 0.025
SIGMA_MM = 0.05
STEM = "SP058_dorsal_neuron_density"


def projected_density(x, y):
    edges = [np.arange(np.floor(values.min() / BIN_MM) - 1, np.ceil(values.max() / BIN_MM) + 2) * BIN_MM
             for values in (x, y)]
    counts, _, _ = np.histogram2d(x, y, bins=edges)
    density = gaussian_filter(counts, sigma=SIGMA_MM / BIN_MM, mode="constant") / BIN_MM**2
    ix, iy = [np.searchsorted(edge, values, side="right") - 1 for edge, values in zip(edges, (x, y))]
    return density[ix, iy]


def main():
    units = pd.read_parquet(OUT_V2 / "tuning_meso.pqt", columns=["x", "y", "session", "n_trials"])
    units = units.loc[units.session.map(SUBJ).eq("SP058") & units.n_trials.ge(MIN_TRIALS)
                      & ~units.session.isin(excluded_sessions())]
    x, y = units.x.abs().to_numpy(), units.y.to_numpy()
    if not (np.isfinite(x).all() and np.isfinite(y).all() and (x >= XLIM[0]).all() and (x <= XLIM[1]).all()
            and (y >= YLIM[0]).all() and (y <= YLIM[1]).all()):
        raise ValueError("Some recorded SP058 neurons lie outside the slide's map extent.")
    density = projected_density(x, y)
    order = np.argsort(density)
    norm = LogNorm(*np.percentile(density, [1, 99]), clip=True)
    width = MAP_HEIGHT_IN * (XLIM[1] - XLIM[0]) / (YLIM[1] - YLIM[0])
    fig = plt.figure(figsize=(width, MAP_HEIGHT_IN), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.scatter(x[order], y[order], c=density[order], norm=norm, cmap="viridis",
               s=0.13, linewidths=0, rasterized=True)
    edges, extent = cortical_outline()
    ax.imshow(edges, extent=extent, origin="upper", cmap="Greys", vmin=0, vmax=1.6,
              interpolation="antialiased", zorder=3, alpha=0.6)
    ax.set(xlim=XLIM, ylim=YLIM, aspect="equal")
    ax.set_axis_off()
    stem = REPORT_FIGURES / STEM
    for ext in (".svg", ".png"):
        fig.savefig(stem.with_suffix(ext), dpi=600, facecolor="white")
    plt.close(fig)
    print(f"{len(units):,} neuron-session dots, {units.session.nunique()} sessions, {width:.3f} × {MAP_HEIGHT_IN:g} in.")


if __name__ == "__main__":
    main()
