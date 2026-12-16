"""Figures + summary numbers.

tracking_qc.pdf        ROICaT tracking QC per mouse (qc.py output)
chronic_stability.pdf  cross-day reliability metrics (stability.py output),
                       every metric against its even/odd within-day baseline
summary.txt
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from scipy.stats import ttest_1samp

OUT = Path(__file__).resolve().parent / "output"
BINS = [0, 2, 7, 14, 30, 1000]
BIN_LAB = ["1-2", "3-7", "8-14", "15-30", ">30"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 7,
                     "pdf.fonttype": 42})


def _ticks(a, x=True, y=True):
    if x:
        a.xaxis.set_major_locator(MaxNLocator(3))
    if y:
        a.yaxis.set_major_locator(MaxNLocator(3))


def normalised(p):
    """Every metric as the fraction of its within-day (even/odd) baseline kept
    across days: 1 = as reproducible as within a day, 0 = chance."""
    out = pd.DataFrame(index=p.index)
    out["profile"] = p.stability
    out["activity level"] = p.act_x / p.act_w
    for v in ("stim", "reward"):   # the choice map is too unreliable within a day (r~0.14)
        out[f"{v} map"] = p[f"sel_{v}_x"] / p[f"sel_{v}_w"]
    for v in ("stim", "choice"):
        ch = p[f"{v}_sig"] / 2           # same-sign significant by chance
        out[f"{v} sensitivity"] = (p[f"{v}_kept_x"] - ch) / (p[f"{v}_kept_w"] - ch)
    # decoders, chance from label shuffles; the choice decoder is not normalised:
    # its within-day accuracy is often near chance, so the per-pair ratio diverges
    sh = p["dec_stim_shuf"]
    out["stim decoder"] = (p["dec_stim_x"] - sh) / (p["dec_stim_w"] - sh)
    out = out[["profile", "activity level", "stim map", "reward map", "stim sensitivity",
               "stim decoder", "choice sensitivity"]]
    return out


def qc_figure(qc, sess):
    subjects = sorted(qc.subject.unique())
    t = qc[(qc.uid != "") & qc.qc_pass]
    fig = plt.figure(figsize=(12, 5.2), constrained_layout=True)
    gs = fig.add_gridspec(2, len(subjects))
    for k, s in enumerate(subjects):
        g = t[t.subject == s]
        S = sorted(g.session.unique())
        U = {x: set(g.uid[g.session == x]) for x in S}
        n_all = qc[qc.subject == s].groupby("session").size()
        M = np.array([[len(U[a] & U[b]) / n_all[a] for b in S] for a in S])
        a = fig.add_subplot(gs[0, k])
        im = a.imshow(M, vmin=0, vmax=1, cmap="viridis")
        a.set_title(f"{s} ({len(S)} sessions)", fontsize=7)
        lab = [x[5:10] for x in S]
        step = max(1, len(S) // 4)
        a.set_xticks(range(0, len(S), step)), a.set_xticklabels(lab[::step], rotation=90, fontsize=5)
        a.set_yticks(range(0, len(S), step)), a.set_yticklabels(lab[::step], fontsize=5)
        if k == 0:
            a.set_ylabel("a  fraction of row-session\nneurons tracked in column session")
    fig.colorbar(im, ax=fig.axes[-1], shrink=0.7)
    # b deviation vs nearest-neighbour distance
    a = fig.add_subplot(gs[1, 0:2])
    bins = np.logspace(-1.5, 1.6, 50)
    d = qc[qc.dev_px.notna()]
    a.hist(d.dev_px, bins, histtype="step", color="k", density=True,
           label="tracked ROI: distance to\nits consensus position")
    a.hist(d.nn_px / 2, bins, histtype="step", color="C1", density=True,
           label="half the distance to\nthe nearest neuron ROI")
    a.set_xscale("log")
    a.set(xlabel="pixels (~2 µm)", ylabel="density",
          title=f"b  spatial QC: {100 * d.qc_pass.mean():.1f}% of (neuron, session) pass")
    a.legend(frameon=False, fontsize=6)
    a.yaxis.set_major_locator(MaxNLocator(3))
    # c, d neurons tracked in >= k sessions
    a = fig.add_subplot(gs[1, 2:4])
    a2 = fig.add_subplot(gs[1, 4:6])
    for k, s in enumerate(subjects):
        g = t[t.subject == s]
        ns = g.session.nunique()
        cnt = g.groupby("uid").session.nunique()
        kk = np.arange(1, ns + 1)
        surv = np.array([(cnt >= x).sum() for x in kk])
        a.plot(kk, surv, "-", color=f"C{k}", label=s)
        a2.plot(kk / ns, surv / sess[sess.subject == s].n_neurons.median(), "-", color=f"C{k}", label=s)
    a.set(yscale="log", xlabel="number of sessions k", ylabel="neurons tracked (QC) in ≥ k sessions",
          title="c  neurons tracked across sessions")
    a2.set(xlabel="fraction of the mouse's sessions", ylabel="÷ median neurons per session",
           title="d  same, normalised")
    a.legend(frameon=False, fontsize=6)
    _ticks(a, y=False), _ticks(a2)
    fig.savefig(OUT / "tracking_qc.pdf")
    fig.savefig(OUT / "tracking_qc.png", dpi=150)
    plt.close(fig)


NATURE_DOUBLE_IN = 183 / 25.4     # Nature double-column width
NATURE_RC = {"font.family": "sans-serif",
             "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
             "font.size": 6, "axes.titlesize": 6, "axes.labelsize": 6, "xtick.labelsize": 5,
             "ytick.labelsize": 5, "legend.fontsize": 5, "lines.markersize": 2.5,
             "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5}


def panel_letters(fig, axes, letters="abcdefgh"):
    """Bold 8 pt panel letters at the top left of each panel's bounding box
    (axes plus labels and title)."""
    fig.canvas.draw()
    r, inv = fig.canvas.get_renderer(), fig.transFigure.inverted()
    for a, l in zip(axes, letters):
        bb = a.get_tightbbox(r).transformed(inv)
        fig.text(bb.x0, bb.y1, l, fontsize=8, fontweight="bold", ha="left", va="top")


def main_figure(pairs, neurons):
    with plt.rc_context(NATURE_RC):
        return _main_figure(pairs, neurons)


# one colour per metric/variable, used in every panel; dotted = same-day
# (even vs odd) baseline, thin grey solid = chance
MCOL = {"profile": "k", "act": "C5", "stim": "C2", "choice": "C1", "reward": "C4"}
BASE = dict(ls=":", lw=1.2)
CHANCE = dict(color="0.6", lw=.6, ls="-")
TCOL = {"1-2 days": "C0", ">14 days": "C3"}           # time-interval colours (c, h)
MOUSE_MK = ["o", "s", "^", "v", "D", "P"]
# mouse colours chosen to avoid the metric and time colours above
MOUSE_COL = ["#e377c2", "#bcbd22", "#17becf", "#e7ba52", "#393b79", "#a55194"]


def _main_figure(pairs, neurons):
    from matplotlib.lines import Line2D
    subjects = sorted(pairs.subject.unique())
    shade = dict(zip(subjects, MOUSE_COL))
    mk = dict(zip(subjects, MOUSE_MK))
    p = pairs.assign(dtbin=pd.cut(pairs.dt, BINS, labels=BIN_LAB))
    x = np.arange(len(BIN_LAB))

    def by_bin(series):   # subject means per bin -> (bins, subjects)
        return series.groupby([p.subject, p.dtbin], observed=True).mean().unstack(0).reindex(BIN_LAB)

    def style_legend(a, **kw):   # explains dotted baseline / grey chance
        h = [Line2D([], [], color="k", **BASE), Line2D([], [], **CHANCE)]
        return a.legend(h, ["same day, even vs odd", "chance"], frameon=False, fontsize=5, **kw)

    fig, ax = plt.subplots(2, 4, figsize=(NATURE_DOUBLE_IN, 4.3), constrained_layout=True)
    # a profile similarity
    a = ax[0, 0]
    m = by_bin(p.rx)
    for s in subjects:
        a.plot(x, m[s], "-", color=shade[s], lw=.7)
    a.plot(x, by_bin(p.rw).mean(axis=1), color="k", label="same day, even vs odd", **BASE)
    a.plot(x, m.mean(axis=1), "-o", color="k", lw=1.6, ms=2.5, label="other day, same neuron")
    a.plot(x, by_bin(p.rnn).mean(axis=1), "--", color="k", lw=1, label="other day, nearest neuron")
    a.plot(x, by_bin(p.r0).mean(axis=1), label="other day, random neuron", **CHANCE)
    a.set(xticks=x, xticklabels=BIN_LAB, xlabel="days apart", ylabel="profile correlation",
          ylim=(0, .6), title="response profile")
    a.legend(frameon=False, fontsize=5, loc="upper right")
    a.yaxis.set_major_locator(MaxNLocator(3))
    # b stability index per mouse
    a = ax[0, 1]
    m = by_bin(p.stability)
    for s in subjects:
        a.plot(x, m[s], "-", marker=mk[s], color=shade[s], ms=2.5, lw=.7, label=s)
    a.plot(x, m.mean(axis=1), "k-", lw=1.6)
    a.axhline(1, color="0.6", **BASE), a.axhline(0, **CHANCE)
    a.set(xticks=x, xticklabels=BIN_LAB, xlabel="days apart", ylim=(-.05, 1.1),
          ylabel="stability index", title="profile stability index")
    a.legend(frameon=False, fontsize=5, ncol=3, loc="lower left")
    a.yaxis.set_major_locator(MaxNLocator(3))
    # c per neuron
    a = ax[0, 2]
    edges = np.linspace(0, 1, 11)
    for (lo, hi), lab in [((0, 2), "1-2 days"), ((14, 1000), ">14 days")]:
        q = neurons[(neurons.dt > lo) & (neurons.dt <= hi)]
        med = q.groupby(pd.cut(q.rw, edges), observed=False).rx.median()
        a.plot(0.5 * (edges[1:] + edges[:-1]), med.values, "o-", color=TCOL[lab], ms=2.5, label=lab)
    a.plot([0, 1], [0, 1], color="k", label="same-day ceiling", **BASE)
    a.set(xlabel="even/odd reliability", ylabel="across-day r (median)",
          title="per neuron")
    a.legend(frameon=False, fontsize=5)
    _ticks(a)
    # d activity level and selectivity maps (raw)
    a = ax[0, 3]
    for k, lab in [("act", "activity level"), ("reward", "reward d'"),
                   ("stim", "stimulus d'"), ("choice", "choice d'")]:
        col = "act" if k == "act" else f"sel_{k}"
        a.plot(x, by_bin(p[f"{col}_w"]).mean(axis=1), color=MCOL[k], **BASE)
        a.plot(x, by_bin(p[f"{col}_x"]).mean(axis=1), "-o", color=MCOL[k], ms=2.5, lw=1.2, label=lab)
    a.axhline(0, **CHANCE)
    a.set(xticks=x, xticklabels=BIN_LAB, xlabel="days apart", ylabel="correlation across neurons",
          ylim=(-0.05, 1.05), title="maps across neurons")
    a.add_artist(a.legend(frameon=False, fontsize=5, ncol=2, loc="center", bbox_to_anchor=(0.5, 0.41)))
    style_legend(a, loc="upper right", bbox_to_anchor=(1, 0.9))
    a.yaxis.set_major_locator(MaxNLocator(3))
    # e sensitivity persistence (raw)
    a = ax[1, 0]
    for v in ("stim", "choice"):
        a.plot(x, by_bin(p[f"{v}_kept_w"]).mean(axis=1), color=MCOL[v], **BASE)
        a.plot(x, by_bin(p[f"{v}_kept_x"]).mean(axis=1), "-o", color=MCOL[v], ms=2.5, lw=1.2,
               label=f"{v} ({100 * p[f'{v}_sig'].mean():.1f}% sig.)")
        a.plot(x, by_bin(p[f"{v}_sig"] / 2).mean(axis=1), **CHANCE)
    a.set(xticks=x, xticklabels=BIN_LAB, xlabel="days apart", ylim=(0, .3),
          ylabel="P(sig., same sign | sig.)",
          title="sensitivity persistence")
    a.add_artist(a.legend(frameon=False, fontsize=5, loc="upper right"))
    style_legend(a, loc="lower right", bbox_to_anchor=(1, 0.06))
    a.yaxis.set_major_locator(MaxNLocator(3))
    # f decoders (raw)
    a = ax[1, 1]
    for v in ("stim", "choice"):
        a.plot(x, by_bin(p[f"dec_{v}_w"]).mean(axis=1), color=MCOL[v], **BASE)
        a.plot(x, by_bin(p[f"dec_{v}_x"]).mean(axis=1), "-o", color=MCOL[v], ms=2.5, lw=1.2, label=v)
        a.plot(x, by_bin(p[f"dec_{v}_shuf"]).mean(axis=1), **CHANCE)
    a.set(xticks=x, xticklabels=BIN_LAB, xlabel="days apart", ylim=(0.45, .75),
          ylabel="balanced accuracy", title="decoders")
    a.add_artist(a.legend(frameon=False, fontsize=5, loc="upper right"))
    style_legend(a, loc="lower left")
    a.yaxis.set_major_locator(MaxNLocator(3))
    # g all metrics normalised: colour = variable, marker = metric type
    a = ax[1, 2]
    N = normalised(p)
    var = {"profile": "profile", "activity level": "act", "stim map": "stim", "reward map": "reward",
           "stim sensitivity": "stim", "stim decoder": "stim", "choice sensitivity": "choice",
           "choice decoder": "choice"}
    for k in N.columns:
        mkr = "s" if "sensitivity" in k else ("^" if "decoder" in k else "o")
        a.plot(x, by_bin(N[k]).mean(axis=1), "-", marker=None if k == "profile" else mkr,
               color=MCOL[var[k]], ms=2.5, lw=2 if k == "profile" else 1, label=k)
    a.axhline(1, color="0.6", **BASE), a.axhline(0, **CHANCE)
    a.plot([], [], color="0.6", label="1 = same-day baseline", **BASE)
    a.plot([], [], label="0 = chance", **CHANCE)
    a.set(xticks=x, xticklabels=BIN_LAB, xlabel="days apart", ylim=(0, 1.1),
          ylabel="fraction of baseline kept", title="all metrics")
    a.legend(frameon=False, fontsize=4.5, ncol=2, loc="lower left", handlelength=1.8, columnspacing=0.8)
    a.yaxis.set_major_locator(MaxNLocator(3))
    # h normalised metrics per mouse at 1-2 vs >14 days
    a = ax[1, 3]
    short = N[p.dt <= 2].groupby(p.subject).mean()
    long_ = N[p.dt > 14].groupby(p.subject).mean()
    xx = np.arange(len(N.columns))
    YMAX = 1.2
    weak = np.array(["choice" in k for k in N.columns])     # baseline near chance: unreliable
    for off, tab, lab in ((-0.2, short, "1-2 days"), (0.2, long_, ">14 days")):
        bars = a.bar(xx + off, tab.mean(), 0.4, color=TCOL[lab], label=lab)
        for b_, w in zip(bars, weak):
            b_.set_alpha(0.35 if w else 1)
        for s_ in tab.index:
            v = tab.loc[s_].values
            a.plot(xx[v <= YMAX] + off, v[v <= YMAX], ".", color="k", ms=2)
            a.plot(xx[v > YMAX] + off, np.full((v > YMAX).sum(), YMAX - 0.03), "^", color="k", ms=2.5)
    a.set_xticks(xx), a.set_xticklabels(N.columns, rotation=60, ha="right", fontsize=5)
    for t, k in zip(a.get_xticklabels(), N.columns):
        t.set_color(MCOL[var[k]])
    a.axhline(1, color="0.6", **BASE)
    a.set(ylabel="fraction of baseline kept", title="per metric", ylim=(0, YMAX))
    a.legend(frameon=False, fontsize=5)
    a.yaxis.set_major_locator(MaxNLocator(3))
    panel_letters(fig, ax.ravel())
    fig.savefig(OUT / "chronic_stability.pdf")
    fig.savefig(OUT / "chronic_stability.png", dpi=150)
    plt.close(fig)
    return N, short, long_


def summary(qc, sess, pairs, N, short, long_):
    t = qc[(qc.uid != "") & qc.qc_pass]
    lines = [f"subjects {pairs.subject.nunique()}, sessions {len(sess)}, pairs {len(pairs)}",
             f"spatial QC pass {100 * qc.qc_pass[qc.dev_px.notna()].mean():.1f}%; median deviation "
             f"{qc.dev_px.median():.2f} px vs nearest-ROI distance {qc.nn_px.median():.2f} px", "",
             "neurons tracked with QC, per mouse:"]
    for s, g in t.groupby("subject"):
        ns = g.session.nunique()
        cnt = g.groupby("uid").session.nunique()
        lines.append(f"  {s}: {ns} sessions, {int(sess[sess.subject == s].n_neurons.median())} neurons/"
                     f"session; in >=2: {(cnt >= 2).sum()}, >=5: {(cnt >= 5).sum()}, >=half: "
                     f"{(cnt >= ns / 2).sum()}, >=80%: {(cnt >= 0.8 * ns).sum()}, all: {(cnt >= ns).sum()}")
    lines += ["", "fraction of even/odd baseline kept (mean ± sem over mice):"]
    for c in N.columns:
        sl = [np.polyfit(np.log10(q.dt), N.loc[q.index, c], 1)[0]
              for _, q in pairs.groupby("subject") if len(q) >= 10]
        lines.append(f"  {c:20s} 1-2 d {short[c].mean():.2f} ± {short[c].sem():.2f}   >14 d "
                     f"{long_[c].mean():.2f} ± {long_[c].sem():.2f}   slope/log10 day "
                     f"{np.mean(sl):+.3f} (t-test p={ttest_1samp(sl, 0).pvalue:.3f}, {len(sl)} mice)")
    p = pairs.assign(dtbin=pd.cut(pairs.dt, BINS, labels=BIN_LAB))
    cols = ["rw", "rx", "rnn", "r0", "stability", "act_w", "act_x", "stim_sig", "stim_kept_w",
            "stim_kept_x", "choice_sig", "choice_kept_w", "choice_kept_x", "dec_stim_w", "dec_stim_x",
            "dec_choice_w", "dec_choice_x"]
    tab = p.groupby(["subject", "dtbin"], observed=True)[cols].mean().groupby(
        level="dtbin", observed=True).mean()
    txt = "\n".join(lines) + "\n\nraw values (mean over mice):\n" + tab.round(3).T.to_string()
    (OUT / "summary.txt").write_text(txt)
    print(txt)


def drift_figure(d):
    with plt.rc_context(NATURE_RC):
        return _drift_figure(d)


def _drift_figure(d):
    """Stimulus decoder across days: transfer matrices, fixed vs recalibrated
    application, weight similarity, forward vs backward transfer."""
    from matplotlib.lines import Line2D
    d = d[d["var"] == "stim"].copy()
    d["adt"] = d.dt.abs()
    d["dtbin"] = pd.cut(d.adt, BINS, labels=BIN_LAB)
    x = np.arange(len(BIN_LAB))
    subjects = sorted(d.subject.unique())
    c = MCOL["stim"]

    def by_bin(q, col):   # mean over mice of per-mouse bin means -> (mean, sem, per-mouse table)
        t = q.groupby(["subject", "dtbin"], observed=True)[col].mean().unstack(0).reindex(BIN_LAB)
        return t.mean(axis=1), t.std(axis=1) / np.sqrt(t.notna().sum(axis=1)), t

    fig = plt.figure(figsize=(NATURE_DOUBLE_IN, 3.9), constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.15])
    top = gs[0].subgridspec(1, len(subjects) + 1, width_ratios=[1] * len(subjects) + [0.06])
    bot = gs[1].subgridspec(1, 3)
    axm = [fig.add_subplot(top[i]) for i in range(len(subjects))]
    # a transfer matrices (fraction of within-day accuracy kept, recalibrated)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("0.85")
    for a, s in zip(axm, subjects):
        q = d[d.subject == s]
        days = sorted(set(q.train) | set(q.test), key=lambda k: pd.Timestamp(k[:10]))
        idx = {k: i for i, k in enumerate(days)}
        M = np.full((len(days), len(days)), np.nan)
        M[q.train.map(idx).values, q.test.map(idx).values] = q.kept_own.values
        im = a.imshow(M, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        dnum = [(pd.Timestamp(k[:10]) - pd.Timestamp(days[0][:10])).days for k in days]
        t = np.unique(np.linspace(0, len(days) - 1, min(3, len(days))).round().astype(int))
        a.set_xticks(t), a.set_xticklabels([dnum[i] for i in t])
        a.set_yticks(t), a.set_yticklabels([dnum[i] for i in t])
        a.set_title(s)
        a.set_xlabel("test day")
        for sp in ("top", "right"):
            a.spines[sp].set_visible(True)
    axm[0].set_ylabel("train day")
    cb = fig.colorbar(im, cax=fig.add_subplot(top[-1]), ticks=[0, 0.5, 1])
    cb.set_label("fraction of baseline kept")
    cb.outline.set_linewidth(0.5)
    # b recalibrated vs fixed
    a = fig.add_subplot(bot[0])
    for col, mk, fc, lab in (("kept_own", "o", c, "recalibrated (own z-score)"),
                             ("kept_fixed", "s", "white", "fixed (training z-score)")):
        m, e, _ = by_bin(d, col)
        a.errorbar(x, m, e, color=c, marker=mk, mfc=fc, ms=3, lw=1.2, capsize=0, label=lab)
    a.axhline(1, color="0.6", **BASE), a.axhline(0, **CHANCE)
    a.set(xticks=x, xticklabels=BIN_LAB, xlabel="days apart", ylabel="fraction of baseline kept",
          ylim=(-0.05, 1.1), title="stimulus decoder applied to another day")
    a.legend(frameon=False, fontsize=5, loc="lower left")
    a.yaxis.set_major_locator(MaxNLocator(3))
    # c weight similarity
    a = fig.add_subplot(bot[1])
    q = d[d.dt > 0]   # one row per unordered pair
    m, e, _ = by_bin(q, "cos_w")
    a.plot(x, m, color=c, **BASE)
    m, e, _ = by_bin(q, "cos_x")
    a.errorbar(x, m, e, color=c, marker="o", ms=3, lw=1.2, capsize=0)
    a.axhline(0, **CHANCE)
    a2 = a.twinx()
    m, e, _ = by_bin(q, "kept_cos")
    a2.errorbar(x, m, e, color="k", marker="D", ms=2.5, lw=0.8, capsize=0)
    a2.set_ylim(0, 1.1), a2.set_ylabel("across / same day")
    a2.spines["right"].set_visible(True), a2.yaxis.set_major_locator(MaxNLocator(3))
    a.set(xticks=x, xticklabels=BIN_LAB, xlabel="days apart", ylabel="cosine of decoder weights",
          title="decoder weights")
    a.set_ylim(bottom=-0.005)
    a.legend([Line2D([], [], color=c, **BASE), Line2D([], [], color=c, marker="o", ms=3),
              Line2D([], [], color="k", marker="D", ms=2.5, lw=.8), Line2D([], [], **CHANCE)],
             ["same day, even vs odd", "day a vs day b", "ratio (right axis)", "chance"],
             frameon=False, fontsize=5, loc="lower left")
    a.yaxis.set_major_locator(MaxNLocator(3))
    # d forward vs backward
    a = fig.add_subplot(bot[2])
    for sel, mk, fc, lab in ((d.dt > 0, "o", c, "trained earlier, tested later"),
                             (d.dt < 0, "o", "white", "trained later, tested earlier")):
        m, e, _ = by_bin(d[sel], "kept_own")
        a.errorbar(x, m, e, color=c, marker=mk, mfc=fc, ms=3, lw=1.2, capsize=0, label=lab)
    a.axhline(1, color="0.6", **BASE), a.axhline(0, **CHANCE)
    a.set(xticks=x, xticklabels=BIN_LAB, xlabel="days apart", ylabel="fraction of baseline kept",
          ylim=(-0.05, 1.1), title="direction in time")
    a.legend(frameon=False, fontsize=5, loc="lower left")
    a.yaxis.set_major_locator(MaxNLocator(3))
    panel_letters(fig, [axm[0], fig.axes[len(subjects) + 1], fig.axes[len(subjects) + 2],
                        fig.axes[len(subjects) + 4]])
    fig.savefig(OUT / "decoder_drift.pdf")
    fig.savefig(OUT / "decoder_drift.png", dpi=150)
    plt.close(fig)


# region colours: Allen hues (visual teal, somatosensory green); the four visual
# areas share one Allen colour, so they get shades of it and their own markers;
# auditory (Allen teal as well) gets a slate blue to stay distinct
RCOL = {"VISp": "#08858C", "VISal": "#03474B", "VISrl": "#19C3D1", "VISa": "#8ED8DE",
        "SSp-bfd": "#188064", "AUD": "#5B6C9A"}
RMK = {"VISp": "o", "VISal": "s", "VISrl": "^", "VISa": "v", "SSp-bfd": "D", "AUD": "P"}


def region_figure(d, pos):
    with plt.rc_context(NATURE_RC):
        return _region_figure(d, pos)


def _region_figure(d, pos):
    """Profile stability index per cortical region."""
    from scipy.stats import wilcoxon
    d = d[d.groupby(["subject", "region"]).dt.transform("size") >= 5].copy()   # >= 5 pairs per mouse and region
    regions = [r for r in RCOL if r in set(d.region)]
    subjects = sorted(d.subject.unique())
    d["dtbin"] = pd.cut(d.dt, BINS, labels=BIN_LAB)
    d["span"] = pd.cut(d.dt, [0, 2, 14, 1000], labels=["1-2 days", "3-14", ">14 days"])
    x = np.arange(len(BIN_LAB))
    edge = dict(mec="k", mew=0.3)
    fig, ax = plt.subplots(1, 4, figsize=(NATURE_DOUBLE_IN, 2.0), constrained_layout=True,
                           gridspec_kw=dict(width_ratios=[1.45, 1, 1, 1]))
    stats = {}

    # a where the regions are (tracked neurons of all mice, dorsal view)
    a = ax[0]
    q = pos[~pos.region.isin(regions)]
    a.scatter(q.ml, q.ap, s=0.3, color="0.85", lw=0, rasterized=True)
    for r in regions:
        q = pos[pos.region == r]
        a.scatter(q.ml, q.ap, s=0.3, color=RCOL[r], lw=0, rasterized=True)
        a.text(q.ml.median(), q.ap.median(), r, fontsize=5, ha="center", va="center",
               color="k" if r == "VISa" else "w", fontweight="bold")
    a.set(xlabel="ML (mm)", ylabel="AP (mm)", aspect="equal", title="tracked neurons, all mice")
    _ticks(a)

    # b stability vs days apart per region (mean over mice of per-mouse bin means)
    a = ax[1]
    for r in regions:
        t = d[d.region == r].groupby(["subject", "dtbin"], observed=True).stab_reg.mean().unstack(0)
        t = t.reindex(BIN_LAB)
        m, e = t.mean(axis=1), t.std(axis=1) / np.sqrt(t.notna().sum(axis=1))
        a.errorbar(x + 0.06 * (regions.index(r) - 2.5), m, e, color=RCOL[r], marker=RMK[r], ms=2.5,
                   lw=0.9, capsize=0, label=r, **edge)
    a.axhline(1, color="0.6", **BASE), a.axhline(0, **CHANCE)
    a.set(xticks=x, xticklabels=BIN_LAB, xlabel="days apart", ylabel="profile stability index",
          ylim=(-0.05, 1.1), title="profile stability per region")
    a.legend(frameon=False, fontsize=4.5, ncol=2, loc="lower left", handlelength=1.2,
             columnspacing=0.6)
    a.yaxis.set_major_locator(MaxNLocator(3))

    # c the ingredients at 1-2 days: r_w, r_x and the two chance levels
    a = ax[2]
    q = d[d.span == "1-2 days"].groupby(["region", "subject"])[["rw", "rx", "r0reg", "r0any"]].mean()
    q = q.groupby("region").mean().reindex(regions)
    xr = np.arange(len(regions))
    for col, mk, fc, lab in (("rw", "o", "white", "$r_w$ same day"), ("rx", "o", None, "$r_x$ 1-2 days"),
                             ("r0reg", "_", None, "$r_0$ same region"), ("r0any", "x", None, "$r_0$ any region")):
        for i, r in enumerate(regions):
            a.plot(i, q.loc[r, col], mk, color=RCOL[r], mfc=fc if fc else RCOL[r], ms=3.5 if mk != "x" else 2.5,
                   mew=0.8 if mk in "_x" else 0.5)
        a.plot([], [], mk, color="0.3", mfc=fc if fc else "0.3", ms=3, label=lab)
    for i, r in enumerate(regions):
        a.plot([i, i], [q.loc[r, "r0any"], q.loc[r, "rw"]], color=RCOL[r], lw=0.4, zorder=0)
    a.set(xticks=xr, ylabel="median profile correlation", title="inputs to the index (1-2 days)",
          ylim=(-0.02, 0.68))
    a.set_xticklabels(regions, rotation=45, ha="right")
    a.legend(frameon=False, fontsize=4.5, loc="upper left", handlelength=1, ncol=2, columnspacing=0.6,
             handletextpad=0.3)
    a.yaxis.set_major_locator(MaxNLocator(3))

    # d per mouse, 1-2 and >14 days
    a = ax[3]
    for k, span in enumerate(("1-2 days", ">14 days")):
        t = d[d.span == span].groupby(["region", "subject"]).stab_reg.mean().unstack()
        for i, r in enumerate(regions):
            if r not in t.index:
                continue
            v = t.loc[r].dropna()
            xx = i + (k - 0.5) * 0.36
            a.bar(xx, v.mean(), 0.32, color=TCOL[span], alpha=0.35, lw=0)
            for s, y in v.items():
                j = subjects.index(s)
                a.plot(xx, y, MOUSE_MK[j], color=MOUSE_COL[j], ms=2, mew=0)
    a.axhline(1, color="0.6", **BASE), a.axhline(0, **CHANCE)
    a.set(xticks=xr, ylabel="profile stability index", ylim=(-0.05, 1.5), title="per mouse",
          yticks=[0, 0.5, 1])
    a.set_xticklabels(regions, rotation=45, ha="right")
    from matplotlib.patches import Patch
    a.legend([Patch(color=TCOL[k], alpha=0.35, lw=0) for k in ("1-2 days", ">14 days")],
             ["1-2 days", ">14 days"], frameon=False, fontsize=5, loc=(0.0, 0.87), ncol=2)
    from matplotlib.lines import Line2D
    a.add_artist(a.get_legend())
    a.legend([Line2D([], [], ls="", marker=MOUSE_MK[j], color=MOUSE_COL[j], ms=2.5) for j in range(len(subjects))],
             subjects, frameon=False, fontsize=4.5, ncol=3, loc=(0.0, 0.69), handletextpad=0.1,
             columnspacing=0.6)

    # statistics for the text (no panel): paired difference to VISp within the same
    # session pairs, and per-mouse linear slope of the index over days apart
    w = d.pivot_table(index=["subject", "a", "b"], columns="region", values="stab_reg")
    for r in regions[1:]:
        diff = (w[r] - w["VISp"]).dropna().groupby("subject").mean()
        p = wilcoxon(diff.values).pvalue if len(diff) >= 4 else np.nan
        stats[r] = dict(diff=diff.mean(), n_mice=len(diff), n_pos=int((diff > 0).sum()), p=p,
                        n_pairs=int((w[r] - w["VISp"]).notna().sum()))
    slopes = {r: pd.Series({s: 10 * np.polyfit(g.dt, g.stab_reg, 1)[0]
                            for s, g in d[d.region == r].groupby("subject") if g.dt.nunique() >= 5})
              for r in regions}
    txt = ["difference to VISp (same pairs, mean over mice):", pd.DataFrame(stats).T.round(3).to_string(),
           "", "slope of the index per 10 days, per mouse:",
           pd.DataFrame(slopes).round(3).to_string()]
    (OUT / "region_stats.txt").write_text("\n".join(txt) + "\n")

    panel_letters(fig, ax)
    fig.savefig(OUT / "regions.pdf")
    fig.savefig(OUT / "regions.png", dpi=150)
    plt.close(fig)
    return stats, slopes


# 20-value profile (stability.PROFILE_LABELS): conditions in order, each with its 0.2 s windows
PROF_CONDS = [("stim L", "stim", 2), ("stim R", "stim", 2), ("corr L", "move", 4), ("corr R", "move", 4),
              ("error", "move", 4), ("correct", "fb", 2), ("error", "fb", 2)]
BLOCK_COL = {"stim": "C2", "move": "C1", "fb": "C4"}
BLOCK_NAME = {"stim": "stimulus", "move": "movement", "fb": "feedback", "all": "whole profile"}
WIN_T = {"stim": ["0", ".2"], "move": ["-.4", "-.2", "0", ".2"], "fb": ["0", ".2"]}
PROF_XLAB = [t for _, blk, _ in PROF_CONDS for t in WIN_T[blk]]


def profile_axis(a, labels=True, fs=4.5, top=1.0):
    """Block shading, condition separators and labels for an x axis over the 20 values."""
    x0 = 0
    for name, blk, n in PROF_CONDS:
        a.axvspan(x0 - 0.5, x0 + n - 0.5, color=BLOCK_COL[blk], alpha=0.08, lw=0)
        if x0:
            a.axvline(x0 - 0.5, color="0.75", lw=0.3)
        if labels:
            a.text(x0 + n / 2 - 0.5, top, name, transform=a.get_xaxis_transform(), ha="center", va="top",
                   fontsize=fs, color=BLOCK_COL[blk])
        x0 += n
    a.set_xticks(np.arange(20)), a.set_xticklabels(PROF_XLAB, rotation=90, fontsize=4)
    a.set_xlim(-0.5, 19.5)


def si_figure(pairs, feats, ex):
    with plt.rc_context(NATURE_RC):
        return _si_figure(pairs, feats, ex)


def _si_figure(pairs, feats, ex):
    """Unpacking the response profile: construction, example population,
    per-feature reliability, reliable neurons only, trial-matched profile."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    fig = plt.figure(figsize=(NATURE_DOUBLE_IN, 6.6), constrained_layout=True)
    gs = fig.add_gridspec(3, 1, height_ratios=[0.8, 1.25, 1])
    r1 = gs[0].subgridspec(1, 2, width_ratios=[1, 1.5])
    r2 = gs[1].subgridspec(1, 6, width_ratios=[1, 1, 1, 1, 1, 0.07])
    r3 = gs[2].subgridspec(1, 4, width_ratios=[1.5, 1, 1, 1])
    letters_ax = []

    # a construction of the profile (schematic)
    a = fig.add_subplot(r1[0])
    letters_ax.append(a)
    a.set_xlim(-0.6, 1.3), a.set_ylim(-0.5, 3.4)
    rows = [("stimulus onset: stim L, stim R (all trials)", "stim", [0, 0.2]),
            ("first movement: correct L, correct R, error", "move", [-0.4, -0.2, 0, 0.2]),
            ("feedback: correct, error", "fb", [0, 0.2])]
    for k, (ev, blk, wins) in enumerate(rows):
        y = 2.6 - 1.1 * k
        a.plot([-0.5, 1.2], [y, y], color="0.7", lw=0.5)
        a.plot([0, 0], [y - 0.35, y + 0.2], color="k", lw=0.8)
        a.text(-0.55, y + 0.3, ev, fontsize=5, ha="left", va="bottom")
        for i, t0 in enumerate(wins):
            a.add_patch(Rectangle((t0, y - 0.25), 0.2, 0.2, color=BLOCK_COL[blk], alpha=(0.75, 0.4)[i % 2],
                                  lw=0))
        a.text(0, y - 0.4, "0", fontsize=4.5, ha="center", va="top")
    a.text(1.25, -0.45, "time from event (s)", fontsize=5, ha="right", va="bottom")
    a.set_axis_off()
    a.set_title("0.2 s windows: 2x2 + 4x3 + 2x2 = 20 values\n(mean over trials; even and odd trials separately)")

    # b example neuron profile
    prof, days = ex["prof"], ex["days"]                 # (sessions, 2, N, 20)
    Ps = (prof - prof.mean(-1, keepdims=True)) / (prof.std(-1, keepdims=True) + 1e-12)
    rx = np.stack([0.5 * (_rowcorr_np(Ps[0, 0], Ps[k, 1]) + _rowcorr_np(Ps[0, 1], Ps[k, 0]))
                   for k in range(1, len(days))])       # (later, N)
    rw0 = _rowcorr_np(Ps[0, 0], Ps[0, 1])
    stab = rx.mean(0)
    order = np.argsort(-stab)
    # matrices: stability thirds (top = most stable), within each third sorted by
    # the feature of the day-0 peak (even trials, display order)
    third = np.array_split(order, 3)
    peak = np.argmax(prof[0, 0], 1)
    mat_order = np.concatenate([t[np.argsort(peak[t], kind="stable")] for t in third])
    a = fig.add_subplot(r1[1])
    letters_ax.append(a)
    i = order[int(0.05 * len(order))]
    x = np.arange(20)
    profile_axis(a, fs=5)
    a.plot(x, prof[0, 0, i], color="k", lw=1, ls=":", label="day 0 even")
    a.plot(x, prof[0, 1, i], color="k", lw=1, label="day 0 odd")
    for k, cc in zip(range(1, len(days)), ["C0", "C9", "C3"]):
        a.plot(x, prof[k, 1, i], color=cc, lw=0.8, label=f"day {days[k]} odd")
    a.set(ylabel="mean deconvolved activity",
          title=f"example neuron ({ex['subject']} {str(ex['uid'][i])[:8]}): $r_w$={rw0[i]:.2f}, "
                f"mean $r_x$={rx.mean(0)[i]:.2f}")
    a.legend(frameon=False, fontsize=4.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 0.93))
    a.set_ylim(top=a.get_ylim()[1] * 1.3)
    a.yaxis.set_major_locator(MaxNLocator(3))

    # c population matrices (shape-normalised, sorted by mean r_x)
    mats = [(Ps[0, 0], "day 0, even"), (Ps[0, 1], "day 0, odd")] + \
           [(Ps[k, 1], f"day {days[k]}, odd") for k in range(1, len(days))]
    for k, (M, t) in enumerate(mats):
        a = fig.add_subplot(r2[k])
        if k == 0:
            letters_ax.append(a)
        im = a.imshow(M[mat_order], aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=2.5,
                      interpolation="nearest")
        for c in (3.5, 15.5):
            a.axvline(c, color="k", lw=0.5)
        for yb in np.cumsum([len(tt) for tt in third])[:-1]:
            a.axhline(yb - 0.5, color="k", lw=0.8)
        a.set_xticks([1.5, 9.5, 17.5]), a.set_xticklabels(["stim", "move", "fb"])
        a.set_title(t)
        if k == 0:
            a.set_ylabel(f"{len(order)} reliable neurons")
            cen = np.cumsum([0] + [len(t) for t in third])
            a.set_yticks(0.5 * (cen[:-1] + cen[1:]) - 0.5)
            a.set_yticklabels([f"most stable\n($r_x$ {np.median(stab[third[0]]):.2f})",
                               f"middle\n({np.median(stab[third[1]]):.2f})",
                               f"least stable\n({np.median(stab[third[2]]):.2f})"], rotation=90, va="center")
        else:
            a.set_yticks([])
    cb = fig.colorbar(im, cax=fig.add_subplot(r2[-1]), ticks=[-2, 0, 2])
    cb.set_label("activity (z over the 20 values)")
    cb.outline.set_linewidth(0.5)

    # d per-feature reliability (reliable neurons, original profile)
    fw, fx, fdt, fsub = feats["fw"], feats["fx"], feats["dt"], feats["subject"]
    a = fig.add_subplot(r3[0])
    letters_ax.append(a)

    def mouse_mean(v, sel):
        return pd.DataFrame(v[sel]).groupby(fsub[sel]).mean().mean(0).values
    w = mouse_mean(fw, np.ones(len(fdt), bool))
    profile_axis(a)
    a.plot(x, w, color="k", label="same day, even vs odd", **BASE)
    for sel, cc, lab in ((fdt <= 2, TCOL["1-2 days"], "1-2 days"), (fdt > 14, TCOL[">14 days"], ">14 days")):
        a.plot(x, mouse_mean(fx, sel), "-o", color=cc, ms=1.8, lw=0.8, label=lab)
    a.axhline(0, **CHANCE)
    a.set(ylabel="correlation across neurons", title="reliability of each value",
          ylim=(0, 0.85))
    a.legend(frameon=False, fontsize=4.5, loc="lower left", ncol=3)
    a.yaxis.set_major_locator(MaxNLocator(3))

    # e, f Fig. 1a, b for reliable neurons; g trial-matched profile
    p = pairs.assign(dtbin=pd.cut(pairs.dt, BINS, labels=BIN_LAB))
    xb = np.arange(len(BIN_LAB))

    def by_bin(q, col):
        t = q.groupby(["subject", "dtbin"], observed=True)[col].mean().unstack(0).reindex(BIN_LAB)
        return t.mean(axis=1), t.std(axis=1) / np.sqrt(t.notna().sum(axis=1))
    q = p[(p.variant == "orig") & (p.group == "reliable")]
    a = fig.add_subplot(r3[1])
    letters_ax.append(a)
    a.plot(xb, by_bin(q, "rw")[0], color="k", label="same day, even vs odd", **BASE)
    m, e = by_bin(q, "rx")
    a.errorbar(xb, m, e, color="k", marker="o", ms=2.5, lw=1.4, capsize=0, label="other day, same neuron")
    a.plot(xb, by_bin(q, "rnn")[0], "--", color="k", lw=1, label="other day, nearest neuron")
    a.plot(xb, by_bin(q, "r0")[0], label="other day, random neuron", **CHANCE)
    a.set(xticks=xb, xticklabels=BIN_LAB, xlabel="days apart", ylabel="profile correlation",
          ylim=(0, 0.85), title="reliable neurons: profile")
    a.legend(frameon=False, fontsize=4.5, loc="upper right")
    a.yaxis.set_major_locator(MaxNLocator(3))

    a = fig.add_subplot(r3[2])
    letters_ax.append(a)
    for g, ls, mfc in (("reliable", "-", "k"), ("all", "-", "white"), ("unreliable", "--", "white")):
        m, e = by_bin(p[(p.variant == "orig") & (p.group == g)], "stability")
        a.errorbar(xb, m, e, color="k", ls=ls, marker="o", mfc=mfc, ms=2.5, lw=1, capsize=0,
                   label={"all": "all neurons", "reliable": f"reliable ($\\geq${REL_HI_TXT})",
                          "unreliable": f"unreliable (<{REL_HI_TXT})"}[g])
    a.axhline(1, color="0.6", **BASE), a.axhline(0, **CHANCE)
    a.set(xticks=xb, xticklabels=BIN_LAB, xlabel="days apart", ylabel="stability index", ylim=(-0.05, 1.1),
          title="stability by reliability")
    a.legend(frameon=False, fontsize=4.5, loc="lower left")
    a.yaxis.set_major_locator(MaxNLocator(3))

    a = fig.add_subplot(r3[3])
    letters_ax.append(a)
    for v, cc, lab in (("orig", "k", "20 values (as Fig. 1)"), ("noerr", "C0", "without error-trial values")):
        m, e = by_bin(p[(p.variant == v) & (p.group == "reliable")], "stability")
        a.errorbar(xb, m, e, color=cc, marker="o", ms=2.5, lw=1, capsize=0, label=lab)
    a.axhline(1, color="0.6", **BASE), a.axhline(0, **CHANCE)
    a.set(xticks=xb, xticklabels=BIN_LAB, xlabel="days apart", ylabel="stability index", ylim=(-0.05, 1.1),
          title="without error trials (reliable)")
    a.legend(frameon=False, fontsize=4.5, loc="lower left")
    a.yaxis.set_major_locator(MaxNLocator(3))

    panel_letters(fig, letters_ax)
    fig.savefig(OUT / "si_profiles.pdf", dpi=300)
    fig.savefig(OUT / "si_profiles.png", dpi=150)
    plt.close(fig)
    return order, rx, rw0


REL_HI_TXT = "0.5"


def _rowcorr_np(A, B):
    A = A - A.mean(1, keepdims=True)
    B = B - B.mean(1, keepdims=True)
    return (A * B).sum(1) / np.sqrt((A * A).sum(1) * (B * B).sum(1) + 1e-12)


GROUP_NAME = {"core": "all core", "stim": "stimulus-tuned", "choice": "choice-tuned",
              "move": "movement-responsive", "outcome": "outcome-tuned", "untuned": "none of these"}
GROUP_COL = {"core": "k", "stim": "C2", "choice": "C1", "move": "#8c564b", "outcome": "C4", "untuned": "0.6"}
OWN_BLOCK = {"stim": "stim", "choice": "move", "move": "move", "outcome": "fb"}
FINE_BINS = [0, 1, 2, 4, 7, 14, 21, 30, 1000]
FINE_LAB = ["1", "2", "3-4", "5-7", "8-14", "15-21", "22-30", ">30"]


def tuning_rates(tp):
    """Per mouse, group and block: Theil-Sen fit of the per-pair stability index
    against days apart -> index at 1 day and slope per 10 days (mice spanning
    >= 10 days with >= 5 pairs)."""
    from scipy.stats import theilslopes
    out = []
    for (s, g, b), q in tp.groupby(["subject", "group", "block"]):
        q = q[np.isfinite(q.stability)]
        if len(q) < 5 or q.dt.max() < 10:
            continue
        sl, ic, _, _ = theilslopes(q.stability.clip(-1, 2), q.dt)
        out.append(dict(subject=s, group=g, block=b, at1=ic + sl, slope10=10 * sl, n_pairs=len(q)))
    return pd.DataFrame(out)


def tuning_figure(tp, el, sizes, ns):
    with plt.rc_context(NATURE_RC):
        return _tuning_figure(tp, el, sizes, ns)


def _tuning_figure(tp, el, sizes, ns):
    """Drift of each part of the profile in core neurons, by tuning group."""
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(NATURE_DOUBLE_IN, 6.4), constrained_layout=True)
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.1])
    r1 = gs[0].subgridspec(1, 3, width_ratios=[0.8, 2.2, 1])
    r2 = gs[1].subgridspec(1, 4)
    r3 = gs[2].subgridspec(1, 3, width_ratios=[1.6, 1, 1])
    letters_ax = []
    groups = ["stim", "choice", "move", "outcome"]
    mice = sorted(tp.subject.unique())
    mcol = dict(zip(sorted(sizes.subject), MOUSE_COL))

    # a group sizes, fraction of core neurons
    a = fig.add_subplot(r1[0])
    letters_ax.append(a)
    for k, g in enumerate(groups):
        f = sizes[g] / sizes.core
        a.bar(k, f.mean(), 0.7, color=GROUP_COL[g], alpha=0.5, lw=0)
        a.scatter(k + np.linspace(-0.2, 0.2, len(f)), f, s=3, c=[mcol[s] for s in sizes.subject], lw=0, zorder=3)
    a.set_xticks(range(4)), a.set_xticklabels(["stim.", "choice", "move.", "outc."])
    a.set(ylabel="fraction of core neurons", ylim=(0, 1),
          title=f"core: {sizes.core.sum():,} of {sizes.tracked.sum():,} tracked")
    a.yaxis.set_major_locator(MaxNLocator(3))

    # b mean shape-normalised profile per group (members on all sessions)
    a = fig.add_subplot(r1[1])
    letters_ax.append(a)
    profile_axis(a, fs=5)
    pc = [f"p{k}" for k in range(20)]
    for g in groups + ["untuned"]:
        q = ns[ns["g_" + g]]
        m = q.groupby("subject")[pc].mean().mean(0).values
        a.plot(np.arange(20), m, "-o", color=GROUP_COL[g], ms=1.5, lw=0.9, label=GROUP_NAME[g])
    a.axhline(0, **CHANCE)
    a.set(ylabel="activity (z over the 20 values)", title="mean profile of each group (core neurons)")
    a.set_ylim(top=a.get_ylim()[1] * 1.25)
    a.legend(frameon=False, fontsize=4.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 0.93))
    a.yaxis.set_major_locator(MaxNLocator(3))

    # c overlap of groups (fraction of row group also in column group)
    a = fig.add_subplot(r1[2])
    letters_ax.append(a)
    core = ns.drop_duplicates(["subject", "uid"])
    M = np.array([[(core["g_" + r] & core["g_" + c]).sum() / max(core["g_" + r].sum(), 1) for c in groups]
                  for r in groups])
    im = a.imshow(M, vmin=0, vmax=1, cmap="Greys")
    for i in range(4):
        for j in range(4):
            a.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=4.5,
                   color="w" if M[i, j] > 0.5 else "k")
    short = ["stim", "choice", "move", "outc."]
    a.set_xticks(range(4)), a.set_xticklabels(short), a.set_yticks(range(4)), a.set_yticklabels(short)
    a.set_title("overlap: fraction of row\ngroup also in column group")

    # d-g block stability index vs days apart, one panel per group
    p = tp.assign(dtbin=pd.cut(tp.dt, FINE_BINS, labels=FINE_LAB))
    xmid = p.groupby("dtbin", observed=True).dt.median().reindex(FINE_LAB).values

    def index_by_bin(q):
        """Stability index from mouse x bin means of r_w, r_x, r_0; mean and s.e.m. over mice."""
        t = q.groupby(["subject", "dtbin"], observed=True)[["rw", "rx", "r0"]].mean()
        t = ((t.rx - t.r0) / (t.rw - t.r0)).unstack(0).reindex(FINE_LAB)
        ok = t.notna().sum(axis=1) >= 3
        return t.mean(axis=1).where(ok), (t.std(axis=1) / np.sqrt(t.notna().sum(axis=1))).where(ok)
    for k, g in enumerate(groups):
        a = fig.add_subplot(r2[k])
        letters_ax.append(a)
        for blk in ("all", "stim", "move", "fb"):
            m, e = index_by_bin(p[(p.group == g) & (p.block == blk)])
            own = blk == OWN_BLOCK[g]
            a.errorbar(xmid, m, e, color=BLOCK_COL.get(blk, "k"), marker="o", ms=2 if own else 1.5,
                       lw=1.4 if own else 0.7, capsize=0, label=BLOCK_NAME[blk])
        a.axhline(1, color="0.6", **BASE), a.axhline(0, **CHANCE)
        a.set(xscale="log", xlabel="days apart", ylim=(-0.1, 1.15),
              title=f"{GROUP_NAME[g]} (n≈{int(p[(p.group == g) & (p.block == 'all')].n.median())}/pair)")
        a.set_xticks([1, 3, 10, 30]), a.set_xticklabels(["1", "3", "10", "30"])
        a.xaxis.set_minor_locator(plt.NullLocator())
        a.yaxis.set_major_locator(MaxNLocator(3))
        if k == 0:
            a.set_ylabel("block stability index")
            a.legend(frameon=False, fontsize=4.5, loc="lower left")

    # h element retention (r_x / r_w across neurons) per group, > 7 days
    a = fig.add_subplot(r3[0])
    letters_ax.append(a)
    fw, fx, fdt, fsub, fg = el["fw"], el["fx"], el["dt"], el["subject"], el["group"]
    for g in ["core"] + groups:
        sel = (fg == g) & (fdt > 7)
        w = pd.DataFrame(fw[sel]).groupby(fsub[sel]).mean()
        x = pd.DataFrame(fx[sel]).groupby(fsub[sel]).mean()
        a.plot(np.arange(20), (x / w).mean(0).values, "-o", color=GROUP_COL[g], ms=1.5,
               lw=1.2 if g == "core" else 0.8, label=GROUP_NAME[g])
    profile_axis(a)
    a.axhline(1, color="0.6", **BASE), a.axhline(0, **CHANCE)
    a.set(ylabel="across-day / within-day\ncorrelation across neurons", ylim=(0, 1.15),
          title="what is kept of each value, >7 days apart")
    a.legend(frameon=False, fontsize=4.5, ncol=3, loc="lower left")
    a.yaxis.set_major_locator(MaxNLocator(3))

    # i, j index at 1 day and slope per 10 days, own block of each group vs the others
    R = tuning_rates(tp)
    for col, ttl, ylim, kk in (("at1", "fit at 1 day apart", (0, 1.15), 0),
                               ("slope10", "drift per 10 days", None, 1)):
        a = fig.add_subplot(r3[1 + kk])
        letters_ax.append(a)
        for i, g in enumerate(groups):
            for j, blk in enumerate(("stim", "move", "fb")):
                v = R[(R.group == g) & (R.block == blk)].set_index("subject")[col]
                xx = i + (j - 1) * 0.25
                own = blk == OWN_BLOCK[g]
                a.bar(xx, v.mean(), 0.22, color=BLOCK_COL[blk], alpha=0.75 if own else 0.3, lw=0)
                a.scatter(np.full(len(v), xx), v, s=2, c=[mcol[s] for s in v.index], lw=0, zorder=3)
        a.axhline(0, **CHANCE)
        if col == "at1":
            a.axhline(1, color="0.6", **BASE)
        a.set_xticks(range(4)), a.set_xticklabels(short)
        a.set(title=ttl, ylabel="block stability index" if kk == 0 else "change in index / 10 days",
              **({"ylim": ylim} if ylim else {}))
        a.yaxis.set_major_locator(MaxNLocator(3))
    a.legend([Line2D([], [], color=BLOCK_COL[b], lw=4, alpha=0.6) for b in ("stim", "move", "fb")],
             [BLOCK_NAME[b] for b in ("stim", "move", "fb")], frameon=False, fontsize=4.5, loc="upper left",
             ncol=3)

    panel_letters(fig, letters_ax, "abcdefghij")
    fig.savefig(OUT / "tuning_drift.pdf", dpi=300)
    fig.savefig(OUT / "tuning_drift.png", dpi=150)
    plt.close(fig)
    return R


def tuning_inputs():
    """Pair table, element table, group sizes and per-neuron group membership
    (membership judged on all sessions of the neuron, for display only)."""
    sys.path.insert(0, str(OUT.parent))
    from tuning import other_session_labels
    tp = pd.read_csv(OUT / "tuning_pairs.csv")
    el = np.load(OUT / "tuning_elements.npz")
    sizes = pd.read_csv(OUT / "tuning_groups.csv")
    tab = pd.read_parquet(OUT / "tuning_neuron_sessions.parquet")
    parts = []
    for s, t in tab.groupby("subject"):
        lab = other_session_labels(t, [])
        lab = lab[lab.core]
        q = t[t.uid.isin(lab.index)].copy()
        for g in ("stim", "choice", "move", "outcome"):
            q["g_" + g] = q.uid.map(lab[g]).astype(bool)
        q["g_untuned"] = ~q[[f"g_{g}" for g in ("stim", "choice", "move", "outcome")]].any(axis=1)
        parts.append(q)
    return tp, el, sizes, pd.concat(parts, ignore_index=True)


def main():
    qc = pd.read_parquet(OUT / "qc_positions.parquet")
    sess = pd.read_csv(OUT / "sessions.csv")
    pairs = pd.read_csv(OUT / "pairs.csv")
    neurons = pd.read_parquet(OUT / "neurons.parquet")
    qc_figure(qc, sess)
    N, short, long_ = main_figure(pairs, neurons)
    summary(qc, sess, pairs, N, short, long_)
    if (OUT / "decoder_drift.parquet").exists():
        drift_figure(pd.read_parquet(OUT / "decoder_drift.parquet"))
    if (OUT / "region_pairs.csv").exists():
        region_figure(pd.read_csv(OUT / "region_pairs.csv"), pd.read_parquet(OUT / "region_positions.parquet"))
    if (OUT / "si_pairs.csv").exists():
        si_figure(pd.read_csv(OUT / "si_pairs.csv"), np.load(OUT / "si_features.npz"),
                  np.load(OUT / "si_example.npz"))
    if (OUT / "tuning_pairs.csv").exists():
        R = tuning_figure(*tuning_inputs())
        R.to_csv(OUT / "tuning_rates.csv", index=False)


if __name__ == "__main__":
    main()
