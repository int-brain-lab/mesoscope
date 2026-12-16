"""Unpacking the response profile (SI).

1. Profile variants, to test whether trial composition drives apparent drift:
   orig      the 20-value profile of stability.py
   noerr     14 values: without the 6 error-trial values (movement and
             feedback windows), whose trial pool mixes stimulus sides in
             proportions that vary between sessions
2. Reliability groups judged on OTHER sessions: for a pair (a, b), a neuron's
   reliability is the median even/odd profile correlation over its sessions
   other than a and b (>= 2 needed), so selection does not share noise with
   r_w or r_x of the pair. reliable: >= REL_HI; unreliable: < REL_HI.
   Chance partner: random other neuron of the same FOV and group.
3. Per-feature reliability: each neuron's profile is shape-normalised (mean 0,
   s.d. 1 over its 20 values) and, per feature, correlated across reliable
   neurons between even and odd trials of a day (w) and between even a and
   odd b (x).
4. Example matrices for one mouse (EX_SUBJECT): an anchor session and later
   sessions at about 1, 7 and 30 days; reliable neurons tracked in all.

Output: output/si_pairs.csv, output/si_features.npz, output/si_example.npz
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from stability import OUT, PROFILE_LABELS, _date, _nearest, _rowcorr, session_summary  # noqa: E402

REL_HI = 0.5
EX_SUBJECT = "SP058"
EX_TARGET = [1, 7, 30]       # days after the anchor session
EX_N = 300


def _partner(groups, rng):
    out = np.full(groups.size, -1)
    for g in np.unique(groups):
        i = np.flatnonzero(groups == g)
        if i.size > 1:
            out[i] = i[(np.arange(i.size) + rng.integers(1, i.size)) % i.size]
    return out


NOERR = np.array([i for i, lab in enumerate(PROFILE_LABELS) if "err" not in lab])


def _shape(P):
    P = P - P.mean(-1, keepdims=True)
    return P / (P.std(-1, keepdims=True) + 1e-12)


def _featcorr(A, B):
    A = A - A.mean(0)
    B = B - B.mean(0)
    return (A * B).sum(0) / np.sqrt((A * A).sum(0) * (B * B).sum(0) + 1e-12)


def load(subject_dir, qc):
    S = {}
    for f in sorted(subject_dir.glob("*.npz")):
        q = qc[(qc.subject == subject_dir.name) & (qc.session == f.stem)].sort_values("row")
        s = session_summary(f, qc_ok=q.qc_pass.values)
        if s is None:
            continue
        S[f.stem] = s
    return S


def pair_rows(a, b, rel_other, rng):
    _, ia, ib = np.intersect1d(a["uid"], b["uid"], return_indices=True)
    uid = a["uid"][ia]
    rel = rel_other.reindex(uid).values
    fov = a["fov"][ia]
    k = _nearest(b["fov"][ib], b["xyz"][ib])
    variants = {"orig": (a["prof"][:, ia], b["prof"][:, ib]),
                "noerr": (a["prof"][:, ia][..., NOERR], b["prof"][:, ib][..., NOERR])}
    groups = {"all": np.isfinite(rel) | np.isnan(rel), "reliable": rel >= REL_HI, "unreliable": rel < REL_HI}
    rows = []
    for v, (Pa, Pb) in variants.items():
        rw_a, rw_b = _rowcorr(Pa[0], Pa[1]), _rowcorr(Pb[0], Pb[1])
        rx = 0.5 * (_rowcorr(Pa[0], Pb[1]) + _rowcorr(Pa[1], Pb[0]))
        for gname, m in groups.items():
            if m.sum() < 20:
                continue
            j = _partner(np.where(m, fov, -1), rng)
            j[~m] = -1
            u = j >= 0
            r0 = 0.5 * (_rowcorr(Pa[0][u], Pb[1][j[u]]) + _rowcorr(Pa[1][u], Pb[0][j[u]]))
            nn = m & (k >= 0)
            rnn = 0.5 * (_rowcorr(Pa[0][nn], Pb[1][k[nn]]) + _rowcorr(Pa[1][nn], Pb[0][k[nn]]))
            r = dict(variant=v, group=gname, n=int(m.sum()),
                     rw=0.5 * (np.median(rw_a[m]) + np.median(rw_b[m])), rx=np.median(rx[m]),
                     r0=np.median(r0), rnn=np.median(rnn))
            r["stability"] = (r["rx"] - r["r0"]) / (r["rw"] - r["r0"])
            rows.append(r)
    # per-feature reliability on reliable neurons, original profile
    m = groups["reliable"]
    feat = None
    if m.sum() >= 20:
        Pa, Pb = _shape(a["prof"][:, ia][:, m]), _shape(b["prof"][:, ib][:, m])
        fw = 0.5 * (_featcorr(Pa[0], Pa[1]) + _featcorr(Pb[0], Pb[1]))
        fx = 0.5 * (_featcorr(Pa[0], Pb[1]) + _featcorr(Pa[1], Pb[0]))
        feat = (fw, fx)
    return rows, feat


def rel_excluding(ns, subject, exclude):
    q = ns[(ns.subject == subject) & ~ns.session.isin(exclude)]
    g = q.groupby("uid").rel
    r = g.median()
    return r[g.size() >= 2]


def example(S, ns, subject):
    """Anchor + sessions near EX_TARGET days later, reliable neurons tracked in all."""
    names = sorted(S, key=_date)
    best = None
    for a in names:
        later = [n for n in names if (_date(n) - _date(a)).days > 0]
        if not later:
            continue
        pick = []
        for t in EX_TARGET:
            n = min(later, key=lambda n: abs((_date(n) - _date(a)).days - t))
            if n not in pick:
                pick.append(n)
        if len(pick) < len(EX_TARGET):
            continue
        sess = [a] + pick
        common = S[a]["uid"]
        for n in pick:
            common = np.intersect1d(common, S[n]["uid"])
        rel = rel_excluding(ns, subject, sess).reindex(common)
        nrel = int((rel >= REL_HI).sum())
        err = sum(abs((_date(n) - _date(a)).days - t) for n, t in zip(pick, EX_TARGET))
        score = nrel - 20 * err
        if best is None or score > best[0]:
            best = (score, sess, common[(rel >= REL_HI).values], rel[(rel >= REL_HI).values].values)
    _, sess, uids, rel = best
    keep = np.argsort(-rel)[:EX_N]
    uids, rel = uids[keep], rel[keep]
    prof = []
    for n in sess:
        idx = pd.Series(np.arange(S[n]["uid"].size), index=S[n]["uid"]).reindex(uids).values
        prof.append(S[n]["prof"][:, idx])                       # (2, N, 20)
    days = np.array([(_date(n) - _date(sess[0])).days for n in sess])
    np.savez(OUT / "si_example.npz", prof=np.stack(prof), uid=uids, rel=rel, sessions=np.array(sess),
             days=days, subject=subject)
    print("example", subject, sess, len(uids), "neurons")


def run(seed=0):
    rng = np.random.default_rng(seed)
    qc = pd.read_parquet(OUT / "qc_positions.parquet")
    ns = pd.read_parquet(OUT / "neuron_sessions.parquet")
    rows, fw, fx, fmeta = [], [], [], []
    for sdir in sorted((OUT / "sessions").iterdir()):
        S = load(sdir, qc)
        for ka, kb in combinations(sorted(S, key=_date), 2):
            _, ia, _ = np.intersect1d(S[ka]["uid"], S[kb]["uid"], return_indices=True)
            if ia.size < 50:
                continue
            r, feat = pair_rows(S[ka], S[kb], rel_excluding(ns, sdir.name, [ka, kb]), rng)
            dt = (_date(kb) - _date(ka)).days
            rows += [dict(subject=sdir.name, a=ka, b=kb, dt=dt, **x) for x in r]
            if feat is not None:
                fw.append(feat[0]), fx.append(feat[1]), fmeta.append((sdir.name, dt))
        if sdir.name == EX_SUBJECT:
            example(S, ns, sdir.name)
        print(sdir.name, len(S), "sessions", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "si_pairs.csv", index=False)
    np.savez(OUT / "si_features.npz", fw=np.array(fw), fx=np.array(fx),
             subject=np.array([m[0] for m in fmeta]), dt=np.array([m[1] for m in fmeta]))


if __name__ == "__main__":
    run()
