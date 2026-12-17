#!/usr/bin/env python3
"""Publication figure for hexagonal dorsal-cortex chronic stability (replaces Beryl region bars).

Matches the typography, margins, and Allen top-view boundaries of
`chronic_stability/report/report.pdf` and `dorsal_maps/maps.py`.
Outputs:
  output/hex_stability.pdf
  output/hex_stability.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.ticker import MaxNLocator
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "dorsal_maps"))

from common import HEX_SIZE, hex_center, hex_unkey, top_boundaries  # noqa: E402
from stability import OUT  # noqa: E402

_ANG = np.deg2rad(30 + 60 * np.arange(6))
HEX_VERTS = HEX_SIZE * np.c_[np.cos(_ANG), np.sin(_ANG)]

NATURE_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 6.5,
    "axes.titlesize": 7.0,
    "axes.labelsize": 6.5,
    "xtick.labelsize": 5.8,
    "ytick.labelsize": 5.8,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
}

# Tight crop around the chronic mesoscope dorsal footprint (right hemisphere)
XLIM = (0.0, 5.45)
YLIM = (-4.25, 0.55)


def draw_hexes(ax, keys, values, norm, cmap, bnd_tuple, size=HEX_SIZE, edge="0.88", lw=0.2):
    bnd, xs, ys = bnd_tuple
    ax.imshow(
        np.ma.masked_where(bnd == 0, bnd),
        extent=[xs[0], xs[-1], ys[-1], ys[0]],
        origin="upper", cmap="Greys", vmin=0, vmax=1.7,
        interpolation="antialiased", zorder=4, alpha=0.58,
    )
    keys = np.asarray(keys)
    values = np.asarray(values, float)
    ok = np.isfinite(values)
    keys, values = keys[ok], values[ok]
    q, r = hex_unkey(keys)
    cx, cy = hex_center(q, r, size)
    hv = HEX_VERTS * (size / HEX_SIZE)
    verts = np.stack([np.c_[x + hv[:, 0], y + hv[:, 1]] for x, y in zip(cx, cy)])
    pc = PolyCollection(verts, array=values, cmap=cmap, norm=norm, edgecolors=edge, linewidths=lw, zorder=2)
    ax.add_collection(pc)
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_aspect("equal")
    ax.set_xticks([0, 2, 4])
    ax.set_yticks([-4, -2, 0])
    return pc


def main():
    hsum = pd.read_csv(OUT / "hex_summary.csv")
    mh = pd.read_csv(OUT / "hex_mouse_summary.csv")
    dp = pd.read_csv(OUT / "hex_pairs.csv")
    bnd_tuple = top_boundaries()

    # Per-interval hex stability (strictly >=2 mice per hex within each bin, equal weight per mouse)
    dt_bins = [
        (1, 2, "1–2 d"),
        (3, 7, "3–7 d"),
        (8, 14, "8–14 d"),
        (15, 30, "15–30 d"),
        (31, 999, ">30 d"),
    ]
    bin_maps = []
    for lo, hi, lbl in dt_bins:
        sub = dp[(dp["dt"] >= lo) & (dp["dt"] <= hi)]
        mh_b = sub.groupby(["hex", "subject"])["stab_hex"].mean().reset_index()
        cnt_m = mh_b.groupby("hex")["subject"].nunique()
        keep_h = cnt_m[cnt_m >= 2].index
        h_b = mh_b[mh_b["hex"].isin(keep_h)].groupby("hex")["stab_hex"].mean().reset_index()
        bin_maps.append((lbl, h_b, int(sub["subject"].nunique())))

    # Restrict spatial maps b, c, d to multi-mouse hexagons (>=2 mice)
    h2 = hsum[hsum["n_mice"] >= 2].copy()
    shared_h = h2["hex"]
    mhs = mh[mh["hex"].isin(shared_h)].copy()

    def adj_r2(y, grp):
        n = len(y); k = grp.nunique()
        ss_tot = np.sum((y - y.mean()) ** 2)
        ss_res = sum(np.sum((v - v.mean()) ** 2) for _, v in y.groupby(grp))
        r2 = 1.0 - ss_res / max(1e-12, ss_tot)
        return float(1.0 - (1.0 - r2) * (n - 1) / max(1, n - k))

    ar2_m_rw = adj_r2(mhs["rw"], mhs["subject"])
    ar2_h_rw = adj_r2(mhs["rw"], mhs["hex"])
    ar2_m_st = adj_r2(mhs["stab_all"], mhs["subject"])
    ar2_h_st = adj_r2(mhs["stab_all"], mhs["hex"])

    with plt.rc_context(NATURE_RC):
        fig = plt.figure(figsize=(7.2, 4.25))
        gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.44,
                                    left=0.06, right=0.905, top=0.90, bottom=0.09)

        # ---- Top row: a (Coverage), b (Within-day r_w), c (Within-mouse residual), d (Variance) ----
        gs_top = gs_outer[0].subgridspec(1, 4, width_ratios=[1.0, 1.0, 1.0, 1.1], wspace=0.46)
        ax_a = fig.add_subplot(gs_top[0, 0])
        ax_b = fig.add_subplot(gs_top[0, 1])
        ax_c = fig.add_subplot(gs_top[0, 2])
        ax_d = fig.add_subplot(gs_top[0, 3])

        # Panel a: Coverage (# mice per hex, showing all >=30-neuron hexes and noting >=2-mouse subset)
        pc_a = draw_hexes(ax_a, hsum["hex"], hsum["n_mice"], Normalize(0.5, 6.5), "YlGnBu", bnd_tuple)
        ax_a.set_title(f"Coverage (≥30 cells)\n({len(h2)}/{len(hsum)} hexes ≥2m)", fontsize=6.1, fontweight="bold", pad=3)
        ax_a.set_ylabel("AP (mm)")
        ax_a.set_xlabel("ML (mm)")

        # Panel b: Within-day reliability r_w (>=2 mice)
        pc_b = draw_hexes(ax_b, h2["hex"], h2["rw"], Normalize(0.18, 0.52), "viridis", bnd_tuple)
        ax_b.set_title("Within-day reliability\n(median $r_w$, ≥2 mice)", fontsize=6.1, fontweight="bold", pad=3)
        ax_b.set_xlabel("ML (mm)")
        ax_b.set_yticklabels([])

        # Panel c: Mouse-centered spatial residual (>=2 mice)
        pc_c = draw_hexes(ax_c, h2["hex"], h2["stab_centered"], TwoSlopeNorm(0.0, vmin=-0.16, vmax=0.16), "RdBu_r", bnd_tuple)
        rap = spearmanr(h2["ap"], h2["stab_centered"]).statistic
        rml = spearmanr(h2["ml"], h2["stab_centered"]).statistic
        ax_c.set_title(f"Within-mouse residual\n(AP $r$={rap:+.2f}, ML $r$={rml:+.2f})", fontsize=6.1, fontweight="bold", pad=3)
        ax_c.set_xlabel("ML (mm)")
        ax_c.set_yticklabels([])

        # Force draw/layout so we can align Panel d height and top-row colorbars cleanly to exact hex box
        fig.canvas.draw()
        pos_a = ax_a.get_position()
        pos_b = ax_b.get_position()
        pos_c = ax_c.get_position()
        # Shift b and c slightly left so d has plenty of room on the right
        ax_b.set_position([pos_a.x1 + 0.065, pos_a.y0, pos_b.width, pos_a.height])
        pos_b = ax_b.get_position()
        ax_c.set_position([pos_b.x1 + 0.070, pos_a.y0, pos_c.width, pos_a.height])
        pos_c = ax_c.get_position()
        d_x0 = pos_c.x1 + 0.130
        ax_d.set_position([d_x0, pos_a.y0, 0.975 - d_x0, pos_a.height])

        # Place crisp slim colorbars right next to a, b, c
        for pos_i, pc_i, ticks_i, lbl_i in [
            (pos_a, pc_a, [1, 3, 6], "# mice"),
            (pos_b, pc_b, [0.2, 0.35, 0.5], "$r_w$"),
            (pos_c, pc_c, [-0.15, 0.0, 0.15], "Δ stab"),
        ]:
            cax_i = fig.add_axes([pos_i.x1 + 0.006, pos_i.y0 + 0.008, 0.009, pos_i.height - 0.016])
            cb_i = fig.colorbar(pc_i, cax=cax_i, ticks=ticks_i)
            cb_i.set_label(lbl_i, fontsize=5.1, labelpad=2)
            cb_i.ax.tick_params(labelsize=5.2, pad=1.5)

        # Panel d: Spatial vs mouse variance (adj R^2)
        x = np.array([0, 1])
        w = 0.35
        ax_d.bar(x - w / 2, [max(0.0, ar2_h_rw) * 100, max(0.0, ar2_h_st) * 100], w, color="#1B7A78", label="Hex location")
        ax_d.bar(x + w / 2, [max(0.0, ar2_m_rw) * 100, max(0.0, ar2_m_st) * 100], w, color="#16324F", label="Mouse identity")
        ax_d.text(0 - w / 2, max(0.0, ar2_h_rw) * 100 + 1.0, f"{ar2_h_rw*100:.1f}%", ha="center", va="bottom", fontsize=5.1, fontweight="bold", color="#1B7A78")
        ax_d.text(0 + w / 2, max(0.0, ar2_m_rw) * 100 + 1.0, f"{ar2_m_rw*100:.1f}%", ha="center", va="bottom", fontsize=5.1, fontweight="bold", color="#16324F")
        ax_d.text(1 - w / 2, 1.0, f"{ar2_h_st*100:.1f}%\n(≈0)", ha="center", va="bottom", fontsize=4.9, fontweight="bold", color="#1B7A78")
        ax_d.text(1 + w / 2, max(0.0, ar2_m_st) * 100 + 1.0, f"{ar2_m_st*100:.1f}%", ha="center", va="bottom", fontsize=5.1, fontweight="bold", color="#16324F")
        ax_d.set_xticks(x)
        ax_d.set_xticklabels(["Within-day\n$r_w$", "Cross-day\nstability"], fontsize=5.5)
        ax_d.set_ylabel("Adj. $R^2$ (%)", fontsize=5.8, labelpad=2)
        ax_d.set_ylim(0, 39)
        ax_d.set_title("Spatial vs. mouse\nvariance (≥2 mice)", fontsize=6.1, fontweight="bold", pad=3)
        ax_d.legend(frameon=False, fontsize=4.9, loc="upper right")
        ax_d.yaxis.set_major_locator(MaxNLocator(4))

        for ax_i, let in zip([ax_a, ax_b, ax_c, ax_d], "abcd"):
            ax_i.text(-0.18, 1.15, let, transform=ax_i.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="left")

        # ---- Bottom row: e (5-interval Stability strip with shared colorbar) ----
        gs_bot = gs_outer[1].subgridspec(1, 5, wspace=0.08)
        stab_norm = Normalize(0.20, 0.72)
        bot_axes = []
        pc_last = None
        for idx, (lbl, h_b, nm) in enumerate(bin_maps):
            ax = fig.add_subplot(gs_bot[0, idx])
            bot_axes.append(ax)
            pc_last = draw_hexes(ax, h_b["hex"], h_b["stab_hex"], stab_norm, "magma", bnd_tuple)
            ax.set_title(f"{lbl} ({len(h_b)} hex)\nmed {h_b['stab_hex'].median():.2f} (SD {h_b['stab_hex'].std():.2f})", fontsize=5.8, fontweight="bold", pad=3)
            ax.set_xlabel("ML (mm)")
            if idx == 0:
                ax.set_ylabel("AP (mm)")
            else:
                ax.set_yticklabels([])

        bot_axes[0].text(-0.22, 1.16, "e", transform=bot_axes[0].transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="left")
        fig.canvas.draw()
        pos_last = bot_axes[-1].get_position()
        cax = fig.add_axes([pos_last.x1 + 0.012, pos_last.y0 + 0.010, 0.013, pos_last.height - 0.020])
        cb_e = fig.colorbar(pc_last, cax=cax, ticks=[0.2, 0.45, 0.7])
        cb_e.set_label("stability index", fontsize=5.6, labelpad=3)
        cb_e.ax.tick_params(labelsize=5.4, pad=2)

        fig.savefig(OUT / "hex_stability.pdf")
        fig.savefig(OUT / "hex_stability.png", dpi=180)
        plt.close(fig)
        print("Saved hex_stability.pdf and hex_stability.png")


if __name__ == "__main__":
    main()
