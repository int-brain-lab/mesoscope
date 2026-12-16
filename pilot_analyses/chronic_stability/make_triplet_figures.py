#!/usr/bin/env python3
"""Publication figures for the Chronic Triplet (#2, #4, #7) + Falsification Controls.

Matches the exact visual language, width (7.2 in), typography, and restrained
scientific palette of `hex_stability.pdf` and `chronic_stability/report/report.pdf`.

Outputs:
  output/triplet_cross_context_geometry.pdf (.png)  — Study #2 + 9 reliability/dim/arousal & Aitken controls
  output/triplet_intrinsic_architecture.pdf (.png)  — Studies #4 & #7 + Face/Wheel & Quiet-ITI/SNR controls
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"

NAVY = "#16324F"
TEAL = "#1B7A78"
AMBER = "#C97A1A"
CORAL = "#C04A3E"
PURPLE = "#6A4C93"
SLATE = "#64748B"
LIGHT = "#CBD5E1"

MOUSE_COLORS = {
    "SP054": "#4E79A7",
    "SP058": "#F28E2B",
    "SP061": "#E15759",
    "SP066": "#76B7B2",
    "SP067": "#59A14F",
    "SP072": "#B07AA1",
}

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


def make_figure_study2():
    df_a = pd.read_csv(OUT / "falsify_02_drift" / "zebra_vs_task_controls.csv")
    df_b = pd.read_csv(OUT / "falsify_02_drift" / "aitken_geometry_controls.csv")

    with plt.rc_context(NATURE_RC):
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.75), constrained_layout=True)
        fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.10, wspace=0.10, hspace=0.14)

        # ---- Panel a: Retention vs Delta-t (Zebra vs 20-val Task, incl. dim & rel matched) ----
        ax = axes[0, 0]
        bins = [(1, 2, "1–2d"), (3, 7, "3–7d"), (8, 14, "8–14d"), (15, 999, ">14d")]
        xs = np.arange(len(bins))
        series = [
            ("z300_ret", "Zebra movie (300-bin)", TEAL, "o", "-"),
            ("rm_z20", "Zebra (20-bin, rel-matched)", "#2CA02C", "s", "--"),
            ("task20_ret", "2AFC task (20-val, all rel)", NAVY, "o", "-"),
            ("rm_t20", "2AFC task (20-val, rel-matched)", CORAL, "s", "--"),
        ]
        for col, lbl, c, mk, ls in series:
            meds, q25, q75 = [], [], []
            for lo, hi, _ in bins:
                v = df_a[(df_a["dt_days"] >= lo) & (df_a["dt_days"] <= hi)][col].dropna()
                meds.append(v.median())
                q25.append(v.quantile(0.25))
                q75.append(v.quantile(0.75))
            meds, q25, q75 = np.array(meds), np.array(q25), np.array(q75)
            ax.plot(xs, meds, marker=mk, ls=ls, color=c, lw=1.35, ms=3.8, label=lbl)
            ax.fill_between(xs, q25, q75, color=c, alpha=0.10, linewidth=0)
        ax.axhline(1.0, color="0.55", ls=":", lw=0.7)
        ax.set_xticks(xs)
        ax.set_xticklabels([b[2] for b in bins])
        ax.set_xlabel("Days apart")
        ax.set_ylabel("Normalised retention ($r_x / \\sqrt{r_{w,a} r_{w,b}}$)")
        ax.set_ylim(0.42, 1.03)
        ax.set_title("Cross-context retention vs. interval\n(124 ROICaT pairs, 3 mice)", fontsize=6.6, fontweight="bold", pad=3)
        ax.legend(frameon=False, fontsize=5.3, loc="lower left")

        # ---- Panel b: 7-control comparison ladder (Zebra > Task across ALL controls) ----
        ax = axes[0, 1]
        ctrls = [
            ("Unmatched (300b)", "task20_ret", "z300_ret"),
            ("Dim-matched (20b)", "task20_ret", "z20_ret"),
            ("Arousal-resid (300b)", "task20_ret", "z300_ar_ret"),
            ("Arousal + 20b", "task20_ret", "z20_ar_ret"),
            ("Rel-matched (300b)", "rm_t300", "rm_z300"),
            ("Rel-matched (20b)", "rm_t20", "rm_z20"),
            ("High-rel >0.5 (20b)", "hi20_t", "hi20_z"),
        ]
        y = np.arange(len(ctrls))[::-1]
        for yi, (lbl, ct, cz) in zip(y, ctrls):
            sub = df_a.dropna(subset=[ct, cz])
            mt, mz = sub[ct].median(), sub[cz].median()
            ax.plot([mt, mz], [yi, yi], color="0.72", lw=1.6, zorder=1)
            ax.scatter([mt], [yi], color=NAVY, s=26, zorder=3, label="2AFC task (20-val)" if yi == y[0] else None)
            ax.scatter([mz], [yi], color=TEAL, s=26, zorder=3, label="Passive zebra movie" if yi == y[0] else None)
            ax.text(mz + 0.012, yi, f"+{mz - mt:.2f}", va="center", ha="left", fontsize=5.1, color=TEAL, fontweight="bold")
        ax.set_yticks(y)
        ax.set_yticklabels([c[0] for c in ctrls], fontsize=5.5)
        ax.set_xlabel("Median normalised retention")
        ax.set_xlim(0.54, 0.99)
        ax.set_ylim(-0.6, len(ctrls) + 0.55)
        ax.set_title("Passive movie outlasts task\nacross all controls (all $p < 10^{-12}$)", fontsize=6.6, fontweight="bold", pad=3)
        ax.legend(frameon=False, fontsize=5.1, loc="upper left", ncol=2, bbox_to_anchor=(-0.02, 1.02), columnspacing=0.9, handletextpad=0.3)

        # ---- Panel c: Within-cell drift decoupling + disattenuation bound ----
        ax = axes[1, 0]
        coup_specs = [
            ("300b\nall rel.", "coup_300", TEAL),
            ("20b\ndim-match", "coup_20", "#2CA02C"),
            ("300b\narousal-res", "coup_300_ar", AMBER),
            ("High-rel\n(>0.50)", "coup_hi300", NAVY),
        ]
        rng = np.random.default_rng(1)
        xc = np.arange(len(coup_specs))
        for idx, (lbl, col, c) in enumerate(coup_specs):
            v = df_a[col].dropna().values
            jit = rng.uniform(-0.16, 0.16, size=len(v))
            ax.scatter(idx + jit, v, s=6, color=c, alpha=0.35, linewidths=0)
            med = np.median(v)
            q1, q3 = np.percentile(v, [25, 75])
            ax.plot([idx - 0.22, idx + 0.22], [med, med], color="black", lw=1.6, zorder=4)
            ax.plot([idx, idx], [q1, q3], color="black", lw=1.1, zorder=4)
            ax.text(idx, 0.23, f"{med:+.3f}", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=c)

        # Disattenuated upper bound bar on right
        rz_r = df_a["r_zret_rel"].dropna().median()
        rt_r = df_a["r_tret_rel"].dropna().median()
        r_true = df_a["coup_300"].mean() / np.sqrt(max(0.01, rz_r * rt_r))
        ax.bar([4.15], [r_true], width=0.52, color=CORAL, alpha=0.85, edgecolor="black", linewidth=0.5, zorder=3)
        ax.text(4.15, r_true + 0.015, f"{r_true:+.3f}\n(bound)", ha="center", va="bottom", fontsize=5.2, fontweight="bold", color=CORAL)

        ax.axhline(0.0, color="0.4", ls="--", lw=0.7)
        ax.set_xticks(list(xc) + [4.15])
        ax.set_xticklabels([s[0] for s in coup_specs] + ["Disatt.\n$r_{\\mathrm{true}}$"], fontsize=5.4)
        ax.set_ylabel("Within-cell Spearman $r$\n(zebra vs. task retention)")
        ax.set_ylim(-0.22, 0.32)
        ax.set_title(f"Context-decoupled single-cell drift\n(split-half rel: zebra {rz_r:.2f}, task {rt_r:.2f})", fontsize=6.6, fontweight="bold", pad=3)

        # ---- Panel d: Aitken drift geometry controls (6 mice, 183 pairs) ----
        ax = axes[1, 1]
        vars_order = [("prior", "Prior\n(0.8/0.2)"), ("choice", "Choice"), ("stim", "Stimulus"), ("feedback", "Feedback")]
        xv = np.arange(len(vars_order))
        w = 0.26
        modes = [
            ("raw_iso", "Raw / isotropic null", SLATE),
            ("raw_perm", "Raw / perm. null", TEAL),
            ("z_perm", "Z-scored / perm. null", NAVY),
        ]
        for mi, (sfx, mlbl, c) in enumerate(modes):
            offset = (mi - 1) * w
            means, sems = [], []
            for vkey, _ in vars_order:
                sub = df_b.dropna(subset=[f"{vkey}_{sfx}"])
                # Mouse-level means for error bars + dots
                mm = sub.groupby("subject")[f"{vkey}_{sfx}"].mean()
                means.append(sub[f"{vkey}_{sfx}"].mean())
                sems.append(mm.sem())
            ax.bar(xv + offset, means, width=w * 0.92, color=c, alpha=0.88, label=mlbl, zorder=2)
            # Overlay mouse means on Z-scored/perm bar
            if sfx == "z_perm":
                for vi, (vkey, _) in enumerate(vars_order):
                    mm = df_b.dropna(subset=[f"{vkey}_{sfx}"]).groupby("subject")[f"{vkey}_{sfx}"].mean()
                    ymax_dot = means[vi]
                    for subj, val in mm.items():
                        vplot = min(val, 1.92)
                        ymax_dot = max(ymax_dot, vplot)
                        ax.scatter(vi + offset + rng.uniform(-0.04, 0.04), vplot,
                                   s=12, color=MOUSE_COLORS.get(subj, "black"), edgecolor="white", linewidth=0.3, zorder=4)
                    ax.text(vi + offset, ymax_dot + 0.055, f"{means[vi]:.2f}×", ha="center", va="bottom",
                            fontsize=5.0, fontweight="bold", color=NAVY)
        ax.axhline(1.0, color=CORAL, ls="--", lw=0.85, zorder=1)
        ax.text(-0.42, 1.03, "null = 1.0", ha="left", va="bottom", fontsize=5.1, color=CORAL, fontstyle="italic")
        ax.set_xticks(xv)
        ax.set_xticklabels([v[1] for v in vars_order], fontsize=5.8)
        ax.set_ylabel("|cos(drift, readout)| / null")
        ax.set_ylim(0.0, 2.15)
        ax.set_title("Readout-orthogonal drift geometry\n(6 mice, 183 pairs; 56 biased)", fontsize=6.6, fontweight="bold", pad=3)
        ax.legend(frameon=False, fontsize=5.1, loc="upper left")

        for ax_i, let in zip(axes.flat, "abcd"):
            ax_i.text(-0.14, 1.09, let, transform=ax_i.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="left")

        fig.savefig(OUT / "triplet_cross_context_geometry.pdf")
        fig.savefig(OUT / "triplet_cross_context_geometry.png", dpi=180)
        plt.close(fig)
        print("Saved triplet_cross_context_geometry.pdf/.png")


def make_figure_studies4_7():
    df4a = pd.read_csv(OUT / "falsify_04_hubs" / "trial_hub_controls.csv")
    df4b = pd.read_csv(OUT / "falsify_04_hubs" / "continuous_hub_controls.csv")
    df4e = pd.read_csv(OUT / "falsify_04_hubs" / "hub_enrichment_controls.csv")
    df7r = pd.read_csv(OUT / "falsify_07_timescales" / "timescale_hierarchy_controls.csv")
    df7w = pd.read_csv(OUT / "falsify_07_timescales" / "within_area_prior_controls.csv")
    df7c = pd.read_csv(OUT / "falsify_07_timescales" / "chronic_tau_controls.csv")

    rng = np.random.default_rng(3)
    with plt.rc_context(NATURE_RC):
        fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.75), constrained_layout=True)
        fig.set_constrained_layout_pads(w_pad=0.06, h_pad=0.09, wspace=0.10, hspace=0.16)

        # ---- Panel a (Study #4): Progressive residualization ladder (partial r vs NN) ----
        ax = axes[0, 0]
        ladder = [
            ("Raw\n(trial)", df4a, "raw_r_part", "raw_r_nn", NAVY),
            ("Task\nresid", df4a, "task_r_part", "task_r_nn", "#2B5B84"),
            ("Wheel\n+Task", df4a, "wheel_r_part", "wheel_r_nn", TEAL),
            ("Face+\nWheel", df4a, "face_wheel_r_part", "face_wheel_r_nn", "#2CA02C"),
            ("Cont.\nraw", df4b, "cont_raw_r_part", "cont_raw_r_nn", PURPLE),
            ("Cont.\nF+W res", df4b, "cont_res_r_part", "cont_res_r_nn", AMBER),
        ]
        x = np.arange(len(ladder))
        for i, (lbl, df_, col_p, col_nn, c) in enumerate(ladder):
            sub = df_.dropna(subset=[col_p, col_nn])
            val = sub[col_p].mean()
            nn = sub[col_nn].mean()
            ax.bar(i, val, width=0.58, color=c, alpha=0.86, zorder=2)
            ax.bar(i, nn, width=0.58, color="0.78", hatch="///", edgecolor="0.45", linewidth=0.4, zorder=3,
                   label="Spatial-NN null" if i == 0 else None)
            mm = sub.groupby("subject")[col_p].mean()
            ymax_d = val
            for subj, mv in mm.items():
                ymax_d = max(ymax_d, mv)
                ax.scatter(i + rng.uniform(-0.12, 0.12), mv, s=12, color=MOUSE_COLORS.get(subj, "black"),
                           edgecolor="white", linewidth=0.3, zorder=5)
            ax.text(i, ymax_d + 0.020, f"{val:.2f}", ha="center", va="bottom", fontsize=5.1, fontweight="bold", color=c)
        ax.axvline(3.5, color="0.65", ls=":", lw=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels([l[0] for l in ladder], fontsize=5.1)
        ax.set_ylabel("Hub persistence\n(partial $r$ | rate, SD)")
        ax.set_ylim(0, 0.59)
        ax.set_title("Study #4: Hub persistence\nvs. Face + Wheel controls", fontsize=6.5, fontweight="bold", pad=3)
        ax.legend(frameon=False, fontsize=5.1, loc="upper left")

        # ---- Panel b (Study #4): Top-10% hub retention vs Delta-t ----
        ax = axes[0, 1]
        dt_bins = [(1, 2, "1–2d"), (3, 7, "3–7d"), (8, 14, "8–14d"), (15, 30, "15–30d"), (31, 999, ">30d")]
        xb = np.arange(len(dt_bins))
        for col, lbl, c, mk, ls in [
            ("raw_ov", "Raw hubs (6 mice)", NAVY, "o", "-"),
            ("face_wheel_ov", "Face+Wheel resid (6 mice)", TEAL, "s", "-"),
            ("face_wheel_ov_nn", "Spatial-NN null", SLATE, "^", "--"),
        ]:
            means, sems = [], []
            for lo, hi, _ in dt_bins:
                v = df4a[(df4a["dt_days"] >= lo) & (df4a["dt_days"] <= hi)][col].dropna() * 100.0
                means.append(v.mean())
                sems.append(v.sem() if len(v) > 1 else 0.0)
            ax.errorbar(xb, means, yerr=sems, marker=mk, ls=ls, color=c, lw=1.25, ms=3.5, capsize=1.8, label=lbl)
        ax.axhline(10.0, color="0.6", ls=":", lw=0.7)
        ax.set_xticks(xb)
        ax.set_xticklabels([b[2] for b in dt_bins], fontsize=5.3)
        ax.set_xlabel("Days apart")
        ax.set_ylabel("Top-10% hub retention (%)")
        ax.set_ylim(0, 52)
        ax.set_title("Top-10% cross-area hubs\npersist past >30 days", fontsize=6.5, fontweight="bold", pad=3)
        ax.legend(frameon=False, fontsize=4.9, loc="center left", bbox_to_anchor=(0.01, 0.39))

        # ---- Panel c (Study #4): Functional enrichment before vs after Face+Wheel ----
        ax = axes[0, 2]
        metrics = [("fb_ratio", "Feedback"), ("stim_ratio", "Stimulus"), ("choice_ratio", "Choice"), ("prior_ratio", "Prior")]
        xm = np.arange(len(metrics))
        w = 0.34
        r_raw = df4e[df4e["mode"] == "raw"]
        r_fw = df4e[df4e["mode"] == "face_wheel"]
        v_raw = [r_raw[k].mean() for k, _ in metrics]
        e_raw = [r_raw[k].sem() for k, _ in metrics]
        v_fw = [r_fw[k].mean() for k, _ in metrics]
        e_fw = [r_fw[k].sem() for k, _ in metrics]
        ax.bar(xm - w / 2, v_raw, width=w, yerr=e_raw, capsize=1.8, color=NAVY, alpha=0.86, label=f"Raw (r_beh={r_raw['r_hub_vs_beh_r2'].mean():.2f})")
        ax.bar(xm + w / 2, v_fw, width=w, yerr=e_fw, capsize=1.8, color=TEAL, alpha=0.86, label=f"F+W res (r_beh={r_fw['r_hub_vs_beh_r2'].mean():.2f})")
        ax.axhline(1.0, color=CORAL, ls="--", lw=0.75)
        for i in range(len(metrics)):
            ax.text(xm[i] - w / 2 - 0.02, v_raw[i] + e_raw[i] + 0.04, f"{v_raw[i]:.2f}×", ha="center", va="bottom", fontsize=4.6, color=NAVY, fontweight="bold")
            ax.text(xm[i] + w / 2 + 0.02, v_fw[i] + e_fw[i] + 0.04, f"{v_fw[i]:.2f}×", ha="center", va="bottom", fontsize=4.6, color=TEAL, fontweight="bold")
        ax.set_xticks(xm)
        ax.set_xticklabels([m[1] for m in metrics], fontsize=5.5)
        ax.set_ylabel("Hub / non-hub $|d'|$ ratio")
        ax.set_ylim(0.6, 2.55)
        ax.set_title("Hub enrichment: arousal drives\nmuch of raw feedback peak", fontsize=6.5, fontweight="bold", pad=3)
        ax.legend(frameon=False, fontsize=4.9, loc="upper right")

        # ---- Panel d (Study #7): White-noise-free Quiet-ITI timescale hierarchy ----
        ax = axes[1, 0]
        reg_stats = df7r.groupby("region")["tau_norm_qiti"].agg(["median", "count", lambda s: s.quantile(0.25), lambda s: s.quantile(0.75)])
        reg_stats.columns = ["med", "n", "q25", "q75"]
        reg_stats = reg_stats[reg_stats["n"] >= 8].sort_values("med")
        yr = np.arange(len(reg_stats))
        colors_r = [CORAL if r in ("RSPagl", "VISam", "VISa") else (AMBER if r.startswith("SSp") else TEAL) for r in reg_stats.index]
        ax.barh(yr, reg_stats["med"], color=colors_r, alpha=0.85, height=0.68, zorder=2)
        ax.errorbar(reg_stats["med"], yr,
                    xerr=[reg_stats["med"] - reg_stats["q25"], reg_stats["q75"] - reg_stats["med"]],
                    fmt="none", ecolor="0.25", elinewidth=0.75, capsize=1.5, zorder=3)
        ax.set_yticks(yr)
        ax.set_yticklabels([f"{r} ({int(n)})" for r, n in zip(reg_stats.index, reg_stats["n"])], fontsize=5.3)
        ax.set_xlabel("Quiet-ITI $\\tau_{\\mathrm{norm}}$ (s)")
        ax.set_xlim(0.25, 0.64)
        ax.set_title("Study #7: Quiet-ITI hierarchy\n(sensory→higher $p=4.5\\times 10^{-4}$)", fontsize=6.5, fontweight="bold", pad=3)

        # ---- Panel e (Study #7): Within-area tau vs 0.8/0.2 prior selectivity ----
        ax = axes[1, 1]
        wa_cols = [
            ("Full\nraw", "r_raw_full", NAVY),
            ("Quiet\nITI", "r_qiti", TEAL),
            ("Norm qITI\npart.|SNR", "r_norm_qiti_part_snr", CORAL),
        ]
        xw = np.arange(len(wa_cols))
        for i, (lbl, col, c) in enumerate(wa_cols):
            v = df7w[col].dropna().values
            jit = rng.uniform(-0.15, 0.15, size=len(v))
            ax.scatter(i + jit, v, s=5, color=c, alpha=0.30, linewidths=0)
            m = v.mean()
            se = v.std() / np.sqrt(len(v))
            ax.errorbar([i], [m], yerr=[1.96 * se], fmt="o", color="black", mfc=c, ms=4.5, elinewidth=1.2, capsize=2.5, zorder=5)
            p = wilcoxon(v).pvalue
            ax.text(i, 0.150, f"{m:+.3f}\n($p<10^{{{int(np.floor(np.log10(p)))+1}}}$)", ha="center", va="bottom",
                    fontsize=5.0, fontweight="bold", color=c)
        ax.axhline(0.0, color="0.45", ls="--", lw=0.7)
        ax.set_xticks(xw)
        ax.set_xticklabels([c[0] for c in wa_cols], fontsize=5.4)
        ax.set_ylabel("Within-area Spearman $r$\n($\\tau_i$ vs. prior $|d'|$)")
        ax.set_ylim(-0.08, 0.205)
        ax.set_title("Within-area $\\tau_i$ predicts prior\n(132 region-sessions, SNR-ctrl)", fontsize=6.5, fontweight="bold", pad=3)

        # ---- Panel f (Study #7): Chronic single-cell tau_i persistence controls ----
        ax = axes[1, 2]
        tau_specs = [
            ("Full\nraw", "full_r", "full_r_nn", SLATE),
            ("Full\npart|SNR", "full_r_part_snr", "full_r_nn", NAVY),
            ("Norm\nfull", "norm_full_r_part_snr", "norm_full_r_nn", TEAL),
            ("Norm\nqITI", "norm_qiti_r_part_snr", "norm_qiti_r_nn", AMBER),
            ("Norm\nspont", "norm_spont_r_part_snr", "norm_spont_r_nn", CORAL),
        ]
        xt = np.arange(len(tau_specs))
        for i, (lbl, col_v, col_nn, c) in enumerate(tau_specs):
            sub = df7c.dropna(subset=[col_v, col_nn])
            val = sub[col_v].mean()
            nn = sub[col_nn].mean()
            ax.bar(i, val, width=0.58, color=c, alpha=0.86, zorder=2)
            ax.bar(i, nn, width=0.58, color="0.78", hatch="///", edgecolor="0.45", linewidth=0.4, zorder=3,
                   label="Spatial-NN null" if i == 0 else None)
            mm = sub.groupby("subject")[col_v].mean()
            ymax_d = val
            for subj, mv in mm.items():
                ymax_d = max(ymax_d, mv)
                ax.scatter(i + rng.uniform(-0.12, 0.12), mv, s=12, color=MOUSE_COLORS.get(subj, "black"),
                           edgecolor="white", linewidth=0.3, zorder=5)
            ax.text(i, ymax_d + 0.022, f"{val:.2f}", ha="center", va="bottom", fontsize=5.1, fontweight="bold", color=c)
        ax.set_xticks(xt)
        ax.set_xticklabels([t[0] for t in tau_specs], fontsize=5.1)
        ax.set_ylabel("Chronic $\\tau_i$ persistence ($r$)")
        ax.set_ylim(0, 0.72)
        ax.set_title("Chronic $\\tau_i$: SNR & epoch controls\n(108 pairs, 4 mice; 5–13× NN)", fontsize=6.5, fontweight="bold", pad=3)
        ax.legend(frameon=False, fontsize=5.0, loc="upper right")

        for ax_i, let in zip(axes.flat, "abcdef"):
            ax_i.text(-0.16, 1.09, let, transform=ax_i.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="left")

        fig.savefig(OUT / "triplet_intrinsic_architecture.pdf")
        fig.savefig(OUT / "triplet_intrinsic_architecture.png", dpi=180)
        plt.close(fig)
        print("Saved triplet_intrinsic_architecture.pdf/.png")


if __name__ == "__main__":
    make_figure_study2()
    make_figure_studies4_7()
