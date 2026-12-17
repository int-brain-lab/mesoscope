#!/usr/bin/env python3
"""Hexagonal dorsal-cortex map of chronic neural-code stability.

Replaces discrete Beryl region averages with the exact hexagonal ML-AP partition
from `dorsal_maps/common.py` (pointy-top hexagons on the dorsal CCF surface,
hemispheres folded ML -> |ML|; all 6 chronic mice are right-hemisphere).

Per session pair (a, b) and hex bin k (with >= MIN_HEX tracked QC-passing neurons
placed in bin k in both sessions):
  r_w     = 0.5 * (med r_w(a) + med r_w(b))   even/odd within-day profile corr
  r_x     = med r_x(a, b)                     across-day profile corr
  r_0hex  = med r_x with random other neuron in the SAME hex bin (local chance)
  r_0any  = med r_x with random other neuron in the same FOV
  stab_hex = (r_x - r_0hex) / (r_w - r_0hex)  local-chance normalised stability
  stab_any = (r_x - r_0any) / (r_w - r_0any)  FOV-chance normalised stability

Also computes a mouse-mean-centered ("within-mouse") residual map so spatial
variation across dorsal cortex is separated from between-mouse differences in
overall stability, and tests AP / ML gradients with permutation / mouse-clustered
statistics.

Outputs:
  output/hex_pairs.csv         per (session pair, hex) metrics
  output/hex_summary.csv       per-hex aggregated metrics (coverage, rw, rx, stab 1-2d, >14d, slope)
  output/hex_stats.txt         statistical summary (AP/ML gradients, mouse vs hex variance)
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ttest_1samp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "dorsal_maps"))

from common import HEX_SIZE, bin_neurons, hex_center, hex_unkey  # noqa: E402
from stability import OUT, _date, _rowcorr, session_summary  # noqa: E402

MIN_HEX_NEURONS = 30   # tracked neurons in bin per session pair (matches regions.py floor)
MIN_PAIRS_HEX = 3      # min session pairs for a mouse to contribute a hex bin


def _partner(groups, rng):
    out = np.full(groups.size, -1)
    for g in np.unique(groups):
        i = np.flatnonzero(groups == g)
        if i.size > 1:
            out[i] = i[(np.arange(i.size) + rng.integers(1, i.size)) % i.size]
    return out


def _rx(Pa, Pb, j=None):
    if j is None:
        return 0.5 * (_rowcorr(Pa[0], Pb[1]) + _rowcorr(Pa[1], Pb[0]))
    v = j >= 0
    return 0.5 * (_rowcorr(Pa[0][v], Pb[1][j[v]]) + _rowcorr(Pa[1][v], Pb[0][j[v]]))


def run(hex_size=HEX_SIZE, min_neurons=MIN_HEX_NEURONS, seed=0):
    rng = np.random.default_rng(seed)
    qc = pd.read_parquet(OUT / "qc_positions.parquet")
    rows = []
    for sdir in sorted((OUT / "sessions").iterdir()):
        S = {}
        for f in sorted(sdir.glob("*.npz")):
            q = qc[(qc.subject == sdir.name) & (qc.session == f.stem)].sort_values("row")
            s = session_summary(f, qc_ok=q.qc_pass.values)
            if s is None:
                continue
            xyz = np.load(f, allow_pickle=True)["xyz"][s["row"]]
            s["hex"] = bin_neurons(xyz, fold=True, size=hex_size)
            S[f.stem] = s
        for ka, kb in combinations(sorted(S, key=_date), 2):
            a, b = S[ka], S[kb]
            _, ia, ib = np.intersect1d(a["uid"], b["uid"], return_indices=True)
            same = a["hex"][ia] == b["hex"][ib]
            ia, ib = ia[same], ib[same]
            if ia.size < min_neurons:
                continue
            Pa, Pb = a["prof"][:, ia], b["prof"][:, ib]
            hk, fov = a["hex"][ia], a["fov"][ia]
            j_any = _partner(fov, rng)
            j_hex = _partner(hk, rng)
            rw_a, rw_b = _rowcorr(Pa[0], Pa[1]), _rowcorr(Pb[0], Pb[1])
            rx = _rx(Pa, Pb)
            r0a = np.full(rx.size, np.nan)
            r0h = np.full(rx.size, np.nan)
            r0a[j_any >= 0] = _rx(Pa, Pb, j_any)
            r0h[j_hex >= 0] = _rx(Pa, Pb, j_hex)
            dt = (_date(kb) - _date(ka)).days
            if dt <= 0:
                continue
            # Vectorize grouping by hex bin
            uniq_h, inv, cnts = np.unique(hk, return_inverse=True, return_counts=True)
            for idx_u, (hval, cnt) in enumerate(zip(uniq_h, cnts)):
                if cnt < min_neurons:
                    continue
                m = inv == idx_u
                rw = float(0.5 * (np.median(rw_a[m]) + np.median(rw_b[m])))
                rx_m = float(np.median(rx[m]))
                r0h_m = float(np.nanmedian(r0h[m]))
                r0a_m = float(np.nanmedian(r0a[m]))
                denom_h = rw - r0h_m
                denom_a = rw - r0a_m
                if denom_h <= 0.05 or denom_a <= 0.05:
                    continue
                rows.append(dict(
                    subject=sdir.name, a=ka, b=kb, dt=int(dt),
                    hex=int(hval), n=int(cnt),
                    rw=rw, rx=rx_m, r0hex=r0h_m, r0any=r0a_m,
                    stab_hex=float((rx_m - r0h_m) / denom_h),
                    stab_any=float((rx_m - r0a_m) / denom_a),
                ))
        print(f"  [hex size={hex_size}] {sdir.name}: {len(S)} sessions", flush=True)

    d = pd.DataFrame(rows)
    # Filter mouse-hex cells with >= MIN_PAIRS_HEX pairs
    d = d[d.groupby(["subject", "hex"]).dt.transform("size") >= MIN_PAIRS_HEX].copy()
    q, r = hex_unkey(d["hex"].values)
    ml, ap = hex_center(q, r, size=hex_size)
    d["ml"] = ml
    d["ap"] = ap
    d["span"] = pd.cut(d["dt"], [0, 2, 14, 1000], labels=["1-2d", "3-14d", ">14d"])

    # Within-mouse centered stability (removes global mouse offset!)
    mouse_mean_all = d.groupby("subject")["stab_hex"].transform("mean")
    d["stab_hex_centered"] = d["stab_hex"] - mouse_mean_all

    # Aggregate per hex (equal weight per mouse!)
    mh = d.groupby(["hex", "subject"]).agg(
        ml=("ml", "first"), ap=("ap", "first"),
        n_pairs=("dt", "size"), n_med=("n", "median"),
        rw=("rw", "mean"), rx=("rx", "mean"),
        stab_all=("stab_hex", "mean"),
        stab_centered=("stab_hex_centered", "mean"),
    ).reset_index()

    # Short (1-2d), Long (>14d), and linear slope per 10d per (hex, mouse)
    mh_short = d[d["span"] == "1-2d"].groupby(["hex", "subject"])["stab_hex"].mean().rename("stab_short")
    mh_long = d[d["span"] == ">14d"].groupby(["hex", "subject"])["stab_hex"].mean().rename("stab_long")
    slopes = []
    for (hv, subj), g in d.groupby(["hex", "subject"]):
        if g["dt"].nunique() >= 4 and (g["dt"].max() - g["dt"].min()) >= 7:
            sl = float(10.0 * np.polyfit(g["dt"], g["stab_hex"], 1)[0])
            slopes.append(dict(hex=hv, subject=subj, slope_10d=sl))
    df_sl = pd.DataFrame(slopes).set_index(["hex", "subject"])["slope_10d"] if slopes else pd.Series(dtype=float, name="slope_10d")

    mh = mh.set_index(["hex", "subject"]).join(mh_short).join(mh_long).join(df_sl).reset_index()

    hsum = mh.groupby("hex").agg(
        ml=("ml", "first"), ap=("ap", "first"),
        n_mice=("subject", "nunique"),
        n_pairs_tot=("n_pairs", "sum"),
        n_med=("n_med", "mean"),
        rw=("rw", "mean"),
        rx=("rx", "mean"),
        stab_all=("stab_all", "mean"),
        stab_centered=("stab_centered", "mean"),
        stab_short=("stab_short", "mean"),
        stab_long=("stab_long", "mean"),
        slope_10d=("slope_10d", "mean"),
        n_mice_long=("stab_long", lambda s: int(s.notna().sum())),
        n_mice_slope=("slope_10d", lambda s: int(s.notna().sum())),
    ).reset_index()

    # Statistical tests: within-mouse AP and ML correlations (one r per mouse, tested across mice!)
    mouse_grads = []
    for subj, g in mh.groupby("subject"):
        if len(g) < 8:
            continue
        r_ap_stab = float(spearmanr(g["ap"], g["stab_all"]).statistic)
        r_ml_stab = float(spearmanr(g["ml"], g["stab_all"]).statistic)
        r_ap_rw = float(spearmanr(g["ap"], g["rw"]).statistic)
        r_ml_rw = float(spearmanr(g["ml"], g["rw"]).statistic)
        gs = g.dropna(subset=["slope_10d"])
        r_ap_sl = float(spearmanr(gs["ap"], gs["slope_10d"]).statistic) if len(gs) >= 8 else np.nan
        r_ml_sl = float(spearmanr(gs["ml"], gs["slope_10d"]).statistic) if len(gs) >= 8 else np.nan
        mouse_grads.append(dict(
            subject=subj, n_hex=len(g),
            r_ap_stab=r_ap_stab, r_ml_stab=r_ml_stab,
            r_ap_rw=r_ap_rw, r_ml_rw=r_ml_rw,
            r_ap_slope=r_ap_sl, r_ml_slope=r_ml_sl,
        ))
    gdf = pd.DataFrame(mouse_grads)

    # Variance decomposition on (hex, mouse) means (hexes covered by >= 2 mice): mouse ID vs hex bin!
    shared_h = hsum[hsum["n_mice"] >= 2]["hex"]
    mhs = mh[mh["hex"].isin(shared_h)].copy()
    def adj_r2(y, grp):
        n = len(y); k = grp.nunique()
        ss_tot = np.sum((y - y.mean()) ** 2)
        ss_res = sum(np.sum((v - v.mean()) ** 2) for _, v in y.groupby(grp))
        r2 = 1.0 - ss_res / max(1e-12, ss_tot)
        return float(1.0 - (1.0 - r2) * (n - 1) / max(1, n - k))

    ar2_mouse_stab = adj_r2(mhs["stab_all"], mhs["subject"])
    ar2_hex_stab = adj_r2(mhs["stab_all"], mhs["hex"])
    ar2_mouse_rw = adj_r2(mhs["rw"], mhs["subject"])
    ar2_hex_rw = adj_r2(mhs["rw"], mhs["hex"])

    # Cross-mouse pairwise Spearman r on shared hexes (>=8 shared hexes)
    subjs_u = sorted(mh["subject"].unique())
    pw_rw, pw_st = [], []
    for i in range(len(subjs_u)):
        for j in range(i + 1, len(subjs_u)):
            a_rw = mh[mh["subject"] == subjs_u[i]].set_index("hex")["rw"]
            b_rw = mh[mh["subject"] == subjs_u[j]].set_index("hex")["rw"]
            c_h = a_rw.index.intersection(b_rw.index)
            if len(c_h) >= 8:
                pw_rw.append(float(spearmanr(a_rw.loc[c_h], b_rw.loc[c_h]).statistic))
                a_st = mh[mh["subject"] == subjs_u[i]].set_index("hex")["stab_all"]
                b_st = mh[mh["subject"] == subjs_u[j]].set_index("hex")["stab_all"]
                pw_st.append(float(spearmanr(a_st.loc[c_h], b_st.loc[c_h]).statistic))

    # Pooled hex-level AP/ML correlations on mouse-centered stability (bins with >= 2 mice & all bins)
    r_ap_all, p_ap_all = spearmanr(hsum["ap"], hsum["stab_centered"])
    r_ml_all, p_ml_all = spearmanr(hsum["ml"], hsum["stab_centered"])
    h2 = hsum[hsum["n_mice"] >= 2]
    r_ap_2m, p_ap_2m = spearmanr(h2["ap"], h2["stab_centered"])
    r_ml_2m, p_ml_2m = spearmanr(h2["ml"], h2["stab_centered"])

    lines = [
        f"=== HEXAGONAL DORSAL CORTEX STABILITY (size={hex_size} mm, diam={2*hex_size:.1f} mm, min_n={min_neurons}) ===",
        f"Total pair-hex rows: {len(d):,} | Unique hex bins: {len(hsum)} (>=2 mice: {len(h2)}, >=3 mice: {int((hsum['n_mice']>=3).sum())})",
        f"Short (1-2d, >=2m) bins: {int(h2['stab_short'].notna().sum())} (med={h2['stab_short'].median():.3f}, IQR {h2['stab_short'].quantile(.25):.3f}-{h2['stab_short'].quantile(.75):.3f})",
        f"Long (>14d, >=2m)  bins: {int(h2['stab_long'].notna().sum())} (med={h2['stab_long'].median():.3f}, IQR {h2['stab_long'].quantile(.25):.3f}-{h2['stab_long'].quantile(.75):.3f})",
        f"Drift slope (/10d, >=2m): {int(h2['slope_10d'].notna().sum())} bins (med={h2['slope_10d'].median():+.3f}, IQR {h2['slope_10d'].quantile(.25):+.3f} to {h2['slope_10d'].quantile(.75):+.3f})",
        "",
        "Variance decomposition on shared hexes (>=2 mice, n_mouse_hex=" + str(len(mhs)) + "):",
        f"  Stability index:  adj R^2(mouse) = {ar2_mouse_stab:.3f}  |  adj R^2(hex) = {ar2_hex_stab:.3f}",
        f"  Within-day r_w :  adj R^2(mouse) = {ar2_mouse_rw:.3f}  |  adj R^2(hex) = {ar2_hex_rw:.3f}",
        f"Cross-mouse pairwise Spearman r (>=8 shared hexes, n={len(pw_rw)} mouse pairs):",
        f"  Within-day r_w :  mean r = {np.mean(pw_rw):+.3f} (med {np.median(pw_rw):+.3f})",
        f"  Stability index:  mean r = {np.mean(pw_st):+.3f} (med {np.median(pw_st):+.3f})",
        "",
        "Within-mouse spatial gradients (Spearman r across hexes per mouse):",
        gdf.round(3).to_string(index=False),
    ]
    for col in ["r_ap_stab", "r_ml_stab", "r_ap_rw", "r_ml_rw", "r_ap_slope", "r_ml_slope"]:
        v = gdf[col].dropna()
        t_p = float(ttest_1samp(v, 0.0).pvalue) if len(v) >= 3 else np.nan
        lines.append(f"  mean {col:12s} = {v.mean():+.3f} ± {v.sem():.3f} (t-test vs 0: p={t_p:.3f}, n={len(v)} mice)")
    lines.append(f"\nMouse-centered hex map (all {len(hsum)} hexes): AP r={r_ap_all:+.3f} (p={p_ap_all:.3g}), ML r={r_ml_all:+.3f} (p={p_ml_all:.3g})")
    lines.append(f"Mouse-centered hex map (>=2 mice, {len(h2)} hexes): AP r={r_ap_2m:+.3f} (p={p_ap_2m:.3g}), ML r={r_ml_2m:+.3f} (p={p_ml_2m:.3g})")

    sfx = "" if np.isclose(hex_size, HEX_SIZE) else f"_s{hex_size:g}"
    d.to_csv(OUT / f"hex_pairs{sfx}.csv", index=False)
    mh.to_csv(OUT / f"hex_mouse_summary{sfx}.csv", index=False)
    hsum.to_csv(OUT / f"hex_summary{sfx}.csv", index=False)
    (OUT / f"hex_stats{sfx}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return d, mh, hsum, gdf


if __name__ == "__main__":
    run(hex_size=0.2, min_neurons=30, seed=0)
