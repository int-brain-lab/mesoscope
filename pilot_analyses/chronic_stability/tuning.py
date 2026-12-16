"""Which part of the response profile drifts, and in which neurons?

Follow-up to the collaborator's comments: restrict to neurons that are both
reliable and confidently tracked, split them by what they are tuned to, and
measure how fast each part of the 20-value profile (stability.py) drifts in
each group.

Core neurons of a session pair (a, b), all judged on the neuron's OTHER
sessions (not a or b, >= 2 of them), so selection shares no noise with the
within- and across-day values of the pair:
  reliable   median even/odd profile correlation >= REL_HI
  tracked    median tracking ratio (qc.py deviation / nearest-neighbour
             distance, over all the UID's sessions) < TRACK_MAX. ROICaT's own
             cluster_silhouette is not on the FlatIron mirror for these mice
             (only for SP061_chronic), so this positional score stands in for it.
Tuning groups (overlapping), from full-session tests on the other sessions
(p < ALPHA, Mann-Whitney / Wilcoxon); a neuron belongs to a group when the
test is significant with the same sign in at least MIN_FRAC of its other
sessions:
  stimulus  stim L vs stim R, all trials, 0-0.4 s after stimulus onset
  choice    correct L vs correct R, -0.2-0.2 s around first movement
  movement  -0.2-0.2 s around first movement vs pre-stimulus baseline, all trials
  outcome   correct vs error, 0-0.4 s after feedback
Per pair, group and profile block (stimulus 4 values, movement 12, feedback 4,
all 20): per neuron the even/odd correlation of the block's values within
day (r_w) and across days (r_x, even a vs odd b and odd a vs even b), and r_0
for a random other neuron of the same group and FOV; block stability index =
(med r_x - med r_0) / (med r_w - med r_0) as in stability.py.
Per element (20): profiles shape-normalised (z over the 20 values), then the
correlation across the group's neurons within day and across days.

Output: output/tuning_neuron_sessions.parquet (incl. the shape-normalised
profile p0..p19 per neuron and session), tuning_pairs.csv,
tuning_elements.npz, tuning_groups.csv
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from stability import (BLOCKS, MIN_SHARED, OUT, _date, _rowcorr, session_summary,  # noqa: E402
                       trial_types, windows20)

REL_HI = 0.5
TRACK_MAX = 0.2
ALPHA = 0.01
MIN_FRAC = 0.5
MIN_GROUP = 20             # neurons per group and pair
GROUPS = ("stim", "choice", "move", "outcome")
BLOCKS_ALL = {**BLOCKS, "all": slice(0, 20)}


def tuning_tests(f, rows):
    """Signed full-session tests per neuron (rows of the session file): {group: (sign, p)}."""
    z = np.load(OUT / "sessions20" / f.parent.name / f.name)
    W = windows20(z["B"])[rows]
    T = trial_types(z["stim_left"], z["reward"])
    stim, move, fb = W[..., 0:2].mean(-1), W[..., 3:5].mean(-1), W[..., 6:8].mean(-1)
    out = {}
    for g, x, a, b in (("stim", stim, T["stimL"], T["stimR"]), ("choice", move, T["cL"], T["cR"]),
                       ("outcome", fb, T["corr"], T["err"])):
        out[g] = (np.sign(x[:, a].mean(1) - x[:, b].mean(1)), mannwhitneyu(x[:, a], x[:, b], axis=1).pvalue)
    d = move - W[..., 8]
    out["move"] = (np.sign(d.mean(1)), wilcoxon(d, axis=1, zero_method="zsplit").pvalue)
    return {g: (s, np.nan_to_num(p, nan=1.0)) for g, (s, p) in out.items()}


def neuron_table(sdir, qc):
    """Per subject: session summaries and a per-(uid, session) table of
    reliability, tracking ratio and tuning tests."""
    S, rows = {}, []
    for f in sorted(sdir.glob("*.npz")):
        q = qc[(qc.subject == sdir.name) & (qc.session == f.stem)].sort_values("row")
        s = session_summary(f, qc_ok=q.qc_pass.values)
        if s is None:
            continue
        S[f.stem] = s
        t = tuning_tests(f, s["row"])
        ratio = (q.dev_px / q.nn_px).values[s["row"]]
        shape = _shape(s["prof"]).mean(0).astype(np.float32)          # (n, 20), mean of halves
        rows.append(pd.DataFrame(dict(
            subject=sdir.name, session=f.stem, uid=s["uid"], fov=s["fov"], ratio=ratio,
            rel=_rowcorr(s["prof"][0], s["prof"][1]),
            **{f"{g}_sign": t[g][0] for g in GROUPS}, **{f"{g}_p": t[g][1] for g in GROUPS},
            **{f"p{k}": shape[:, k] for k in range(20)})))
    return S, pd.concat(rows, ignore_index=True)


def other_session_labels(tab, exclude):
    """Per uid, from the sessions not in `exclude`: reliability, tracking, groups."""
    q = tab[~tab.session.isin(exclude)]
    g = q.groupby("uid")
    out = pd.DataFrame(dict(n=g.size(), rel=g.rel.median()))
    out["track"] = tab.groupby("uid").ratio.median().reindex(out.index)   # all sessions
    for v in GROUPS:
        sig = q[f"{v}_p"] < ALPHA
        pos = (sig & (q[f"{v}_sign"] > 0)).groupby(q.uid).sum()
        neg = (sig & (q[f"{v}_sign"] < 0)).groupby(q.uid).sum()
        out[v] = np.maximum(pos, neg).reindex(out.index) >= MIN_FRAC * out.n
    out = out[out.n >= 2]
    out["core"] = (out.rel >= REL_HI) & (out.track < TRACK_MAX)
    return out


def _partner(groups, rng):
    out = np.full(groups.size, -1)
    for g in np.unique(groups[groups >= 0]):
        i = np.flatnonzero(groups == g)
        if i.size > 1:
            out[i] = i[(np.arange(i.size) + rng.integers(1, i.size)) % i.size]
    return out


def _shape(P):
    P = P - P.mean(-1, keepdims=True)
    return P / (P.std(-1, keepdims=True) + 1e-12)


def _featcorr(A, B):
    A = A - A.mean(0)
    B = B - B.mean(0)
    return (A * B).sum(0) / np.sqrt((A * A).sum(0) * (B * B).sum(0) + 1e-12)


def pair_rows(a, b, lab, rng):
    _, ia, ib = np.intersect1d(a["uid"], b["uid"], return_indices=True)
    L = lab.reindex(a["uid"][ia])
    fov = a["fov"][ia]
    core = L.core.fillna(False).values.astype(bool)
    sets = {"core": core, "all_tracked": np.ones(ia.size, bool),
            **{g: core & L[g].fillna(False).values.astype(bool) for g in GROUPS}}
    sets["untuned"] = core & ~np.any([sets[g] for g in GROUPS], 0)
    Pa, Pb = a["prof"][:, ia], b["prof"][:, ib]
    rows, feats = [], {}
    for gname, m in sets.items():
        if m.sum() < MIN_GROUP:
            continue
        j = _partner(np.where(m, fov, -1), rng)
        for blk, sl in BLOCKS_ALL.items():
            A, B = Pa[..., sl], Pb[..., sl]
            rw = 0.5 * (_rowcorr(A[0][m], A[1][m]) + _rowcorr(B[0][m], B[1][m]))
            rx = 0.5 * (_rowcorr(A[0][m], B[1][m]) + _rowcorr(A[1][m], B[0][m]))
            u = m & (j >= 0)
            r0 = 0.5 * (_rowcorr(A[0][u], B[1][j[u]]) + _rowcorr(A[1][u], B[0][j[u]]))
            r = dict(group=gname, block=blk, n=int(m.sum()), rw=np.nanmedian(rw), rx=np.nanmedian(rx),
                     r0=np.nanmedian(r0) if u.sum() >= 10 else np.nan)
            r["stability"] = (r["rx"] - r["r0"]) / (r["rw"] - r["r0"])
            rows.append(r)
        Sa, Sb = _shape(Pa[:, m]), _shape(Pb[:, m])
        feats[gname] = (0.5 * (_featcorr(Sa[0], Sa[1]) + _featcorr(Sb[0], Sb[1])),
                        0.5 * (_featcorr(Sa[0], Sb[1]) + _featcorr(Sa[1], Sb[0])))
    return rows, feats


def run(seed=0):
    rng = np.random.default_rng(seed)
    qc = pd.read_parquet(OUT / "qc_positions.parquet")
    rows, tabs, fw, fx, fmeta, sizes = [], [], [], [], [], []
    for sdir in sorted((OUT / "sessions").iterdir()):
        S, tab = neuron_table(sdir, qc)
        tabs.append(tab)
        lab_all = other_session_labels(tab, [])
        sizes.append(dict(subject=sdir.name, tracked=len(lab_all), core=int(lab_all.core.sum()),
                          **{g: int((lab_all.core & lab_all[g]).sum()) for g in GROUPS},
                          **{f"{g}_all": int(lab_all[g].sum()) for g in GROUPS}))
        for ka, kb in combinations(sorted(S, key=_date), 2):
            if np.intersect1d(S[ka]["uid"], S[kb]["uid"]).size < MIN_SHARED:
                continue
            dt = (_date(kb) - _date(ka)).days
            r, feats = pair_rows(S[ka], S[kb], other_session_labels(tab, [ka, kb]), rng)
            rows += [dict(subject=sdir.name, a=ka, b=kb, dt=dt, **x) for x in r]
            for g, (w, x) in feats.items():
                fw.append(w), fx.append(x), fmeta.append((sdir.name, dt, g))
        print(sdir.name, len(S), "sessions", sizes[-1], flush=True)
    pd.concat(tabs, ignore_index=True).to_parquet(OUT / "tuning_neuron_sessions.parquet")
    pd.DataFrame(rows).to_csv(OUT / "tuning_pairs.csv", index=False)
    pd.DataFrame(sizes).to_csv(OUT / "tuning_groups.csv", index=False)
    np.savez(OUT / "tuning_elements.npz", fw=np.array(fw), fx=np.array(fx),
             subject=np.array([m[0] for m in fmeta]), dt=np.array([m[1] for m in fmeta]),
             group=np.array([m[2] for m in fmeta]))


if __name__ == "__main__":
    run()
