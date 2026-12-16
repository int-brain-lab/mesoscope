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
    bnd_tuple = top_boundaries()

    # Compute variance decomposition & per-mouse gradients for Panel f
    shared_h = hsum[hsum["n_mice"] >= 2]["hex"]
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

    m_grads = []
    for subj, g in mh.groupby("subject"):
        if len(g) >= 8:
            m_grads.append({
                "subject": subj,
                "ap_rw": float(spearmanr(g["ap"], g["rw"]).statistic),
                "ml_rw": float(spearmanr(g["ml"], g["rw"]).statistic),
                "ap_st": float(spearmanr(g["ap"], g["stab_all"]).statistic),
                "ml_st": float(spearmanr(g["ml"], g["stab_all"]).statistic),
            })
    gdf = pd.DataFrame(m_grads)

    with plt.rc_context(NATURE_RC):
        fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.45), constrained_layout=True)
        fig.set_constrained_layout_pads(w_pad=0.06, h_pad=0.08, wspace=0.08, hspace=0.08)

        # Panel a: Coverage (# mice per hex)
        ax = axes[0, 0]
        pc = draw_hexes(ax, hsum["hex"], hsum["n_mice"], Normalize(0.5, 6.5), "YlGnBu", bnd_tuple)
        ax.set_title(f"Coverage\n({len(hsum)} hexes, 0.4 mm)", fontsize=6.5, fontweight="bold", pad=3)
        ax.set_ylabel("AP (mm)")
        ax.set_xticklabels([])
        cb = fig.colorbar(pc, ax=ax, fraction=0.052, pad=0.025, shrink=0.82, ticks=[1, 2, 3, 4, 5, 6])
        cb.set_label("# mice", fontsize=5.6)

        # Panel b: Within-day reliability r_w
        ax = axes[0, 1]
        pc = draw_hexes(ax, hsum["hex"], hsum["rw"], Normalize(0.18, 0.52), "viridis", bnd_tuple)
        ax.set_title("Within-day reliability\n(median $r_w$)", fontsize=6.5, fontweight="bold", pad=3)
        ax.set_xticklabels([]); ax.set_yticklabels([])
        cb = fig.colorbar(pc, ax=ax, fraction=0.052, pad=0.025, shrink=0.82, ticks=[0.2, 0.35, 0.5])
        cb.set_label("$r_w$", fontsize=5.6)

        # Panel c: Short-interval stability (1-2 d)
        stab_norm = Normalize(0.20, 0.72)
        ax = axes[0, 2]
        pc = draw_hexes(ax, hsum["hex"], hsum["stab_short"], stab_norm, "magma", bnd_tuple)
        ax.set_title(f"Stability: 1–2 days\n(med = {hsum['stab_short'].median():.2f})", fontsize=6.5, fontweight="bold", pad=3)
        ax.set_xticklabels([]); ax.set_yticklabels([])
        cb = fig.colorbar(pc, ax=ax, fraction=0.052, pad=0.025, shrink=0.82, ticks=[0.2, 0.45, 0.7])
        cb.set_label("stability index", fontsize=5.6)

        # Panel d: Long-interval stability (>14 d, SAME color scale as c!)
        ax = axes[1, 0]
        pc = draw_hexes(ax, hsum["hex"], hsum["stab_long"], stab_norm, "magma", bnd_tuple)
        ax.set_title(f"Stability: >14 days\n(med = {hsum['stab_long'].median():.2f})", fontsize=6.5, fontweight="bold", pad=3)
        ax.set_xlabel("ML (mm)"); ax.set_ylabel("AP (mm)")
        cb = fig.colorbar(pc, ax=ax, fraction=0.052, pad=0.025, shrink=0.82, ticks=[0.2, 0.45, 0.7])
        cb.set_label("stability index", fontsize=5.6)

        # Panel e: Mouse-centered spatial residual (removes global mouse offset!)
        ax = axes[1, 1]
        pc = draw_hexes(ax, hsum["hex"], hsum["stab_centered"], TwoSlopeNorm(0.0, vmin=-0.16, vmax=0.16), "RdBu_r", bnd_tuple)
        h2 = hsum[hsum["n_mice"] >= 2]
        rap = spearmanr(h2["ap"], h2["stab_centered"]).statistic
        rml = spearmanr(h2["ml"], h2["stab_centered"]).statistic
        ax.set_title(f"Within-mouse residual\n(AP r={rap:+.2f}, ML r={rml:+.2f})", fontsize=6.5, fontweight="bold", pad=3)
        ax.set_xlabel("ML (mm)"); ax.set_yticklabels([])
        cb = fig.colorbar(pc, ax=ax, fraction=0.052, pad=0.025, shrink=0.82, ticks=[-0.15, 0.0, 0.15])
        cb.set_label("Δ stab vs mouse", fontsize=5.6)

        # Panel f: Spatial structure vs mouse variance (adj R^2)
        ax = axes[1, 2]
        x = np.array([0, 1])
        w = 0.34
        ax.bar(x - w / 2, [max(0.0, ar2_h_rw) * 100, max(0.0, ar2_h_st) * 100], w, color="#1B7A78", label="Hex location (spatial)")
        ax.bar(x + w / 2, [max(0.0, ar2_m_rw) * 100, max(0.0, ar2_m_st) * 100], w, color="#16324F", label="Mouse identity")
        ax.text(0 - w / 2, max(0.0, ar2_h_rw) * 100 + 1.0, f"{ar2_h_rw*100:.1f}%", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#1B7A78")
        ax.text(0 + w / 2, max(0.0, ar2_m_rw) * 100 + 1.0, f"{ar2_m_rw*100:.1f}%", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#16324F")
        ax.text(1 - w / 2, 1.0, f"{ar2_h_st*100:.1f}%\n(≈0)", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color="#1B7A78")
        ax.text(1 + w / 2, max(0.0, ar2_m_st) * 100 + 1.0, f"{ar2_m_st*100:.1f}%", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#16324F")
        ax.set_xticks(x)
        ax.set_xticklabels(["Within-day\nreliability $r_w$", "Cross-day\nstability index"])
        ax.set_ylabel("Variance explained (adj. $R^2$, %)")
        ax.set_ylim(0, 38)
        ax.set_title("Spatial vs. mouse\nvariance (≥2 mice)", fontsize=6.5, fontweight="bold", pad=3)
        ax.legend(frameon=False, fontsize=5.4, loc="upper right")
        ax.yaxis.set_major_locator(MaxNLocator(4))

        for ax_i, let in zip(axes.flat, "abcdef"):
            ax_i.text(-0.12, 1.13, let, transform=ax_i.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="left")

        fig.savefig(OUT / "hex_stability.pdf")
        fig.savefig(OUT / "hex_stability.png", dpi=180)
        plt.close(fig)
        print("Saved hex_stability.pdf and hex_stability.png")


if __name__ == "__main__":
    main()
