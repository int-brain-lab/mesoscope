"""Batched GPU ridge decoding of wheel speed with options, to test the
dorsal_maps wheel decoder (gpu_decode.decode_wheel).

decode(F, sets, y, inner="loo"|"trial", lags=(0,), target="speed"|"residual",
       shuffle=False)
- outer 5-fold CV over trials (same folds as gpu_decode / sklearn KFold);
- features standardised on the outer training rows;
- ridge penalty chosen over ALPHAS by exact leave-one-row-out error
  (inner="loo", as RidgeCV and the dorsal_maps decoder), by exact
  leave-one-trial-out error (inner="loto"; rows of one trial are never split,
  same cost as "loo"), or by 4-fold CV over the training trials (inner="trial");
- lags: neural bins b+L (L in lags, clipped at the window edges) are
  concatenated as features for wheel bin b;
- target "residual": wheel speed minus its mean per bin over the outer
  training trials (trial-specific speed; the stereotyped time course is
  removed), R^2 against that residual;
- shuffle: trials of y are permuted (bins kept), a null for trial-specific
  information.
Pass fixed index vectors for all sets, or one index vector per outer fold
for every set. Returns R^2 of the pooled outer-test predictions per set.
"""
from functools import lru_cache

import numpy as np
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ALPHAS = np.logspace(-1, 5, 7)


@lru_cache(maxsize=32)
def _folds(nt, seed=0, n_folds=5):
    from sklearn.model_selection import KFold
    return [(tr, te) for tr, te in KFold(n_folds, shuffle=True, random_state=seed).split(np.arange(nt))]


def lagged(F, lags):
    """F (nt, nb, n) -> (nt, nb, n * len(lags)); lag L uses bin b+L, clipped."""
    nt, nb, n = F.shape
    out = [F[:, np.clip(np.arange(nb) + L, 0, nb - 1)] for L in lags]
    return torch.cat(out, 2) if torch.is_tensor(F) else np.concatenate(out, 2)


def _fit_predict(A, b, Q, alphas):
    """Ridge with centring. A (G, m, p), b (m,), Q (G, q, p) -> predictions
    (G, n_alpha, q) for every alpha."""
    Am, bm = A.mean(1, keepdim=True), b.mean()
    Ac = A - Am
    s, V = torch.linalg.eigh(Ac.transpose(1, 2) @ Ac)
    s = s.clamp(min=0)
    zy = torch.einsum("gmp,gpk,m->gk", Ac, V, b - bm)
    inv = 1 / (s[:, None, :] + alphas[None, :, None])           # (G, a, p)
    W = torch.einsum("gpk,gak->gap", V, inv * zy[:, None])       # (G, a, p)
    return torch.einsum("gqp,gap->gaq", Q - Am, W) + bm


def _loo_best(A, b, alphas):
    Am, bm = A.mean(1, keepdim=True), b.mean()
    Ac, bc = A - Am, b - bm
    s, V = torch.linalg.eigh(Ac.transpose(1, 2) @ Ac)
    s = s.clamp(min=0)
    Z = Ac @ V
    zy = torch.einsum("gnp,n->gp", Z, bc)
    inv = 1 / (s[:, None, :] + alphas[None, :, None])
    yhat = bm + torch.einsum("gnp,gap->gan", Z, inv * zy[:, None])
    h = torch.einsum("gnp,gap->gan", Z ** 2, inv) + 1 / A.shape[1]
    return (((b - yhat) / (1 - h)) ** 2).mean(2).argmin(1)


def _loto_best(A, b, alphas, nb):
    """Alpha with the smallest exact leave-one-trial-out error. Rows of A are
    trials x nb bins (trial-major). For ridge with intercept the held-out
    residuals of trial g are (I - H_gg)^-1 e_g, with H the hat matrix of the
    centred fit plus 1/m (intercept); one eigendecomposition serves all
    alphas and trials."""
    G, m, p = A.shape
    Am, bm = A.mean(1, keepdim=True), b.mean()
    Ac, bc = A - Am, b - bm
    s, V = torch.linalg.eigh(Ac.transpose(1, 2) @ Ac)
    s = s.clamp(min=0)
    Z = Ac @ V                                                    # (G, m, p)
    zy = torch.einsum("gmp,m->gp", Z, bc)
    inv = 1 / (s[:, None, :] + alphas[None, :, None])             # (G, a, p)
    e = b - (bm + torch.einsum("gmp,gap->gam", Z, inv * zy[:, None]))   # (G, a, m)
    nt = m // nb
    Zt = Z.reshape(G, nt, nb, p)
    H = torch.einsum("gtbp,gap,gtcp->gatbc", Zt, inv, Zt) + 1 / m        # (G, a, nt, nb, nb)
    eye = torch.eye(nb, dtype=A.dtype, device=A.device)
    el = torch.linalg.solve(eye - H, e.reshape(G, len(alphas), nt, nb, 1))
    return (el ** 2).mean((2, 3, 4)).argmin(1)


def _spectral_design(A, Q, alphas):
    """Target-independent projection and ridge diagonals for one training fold."""
    _, m, p = A.shape
    Am = A.mean(1, keepdim=True)
    Ac, Qc = A - Am, Q - Am
    if p <= m:
        s, V = torch.linalg.eigh(Ac.transpose(1, 2) @ Ac)
        s = s.clamp(min=0)
        L = Ac @ V                                               # H = L diag(1/(s+a)) L^T
        inv = 1 / (s[:, None, :] + alphas[None, :, None])        # (G, a, r)
        w = inv
        projection = Qc @ V
    else:
        s, U = torch.linalg.eigh(Ac @ Ac.transpose(1, 2))
        s = s.clamp(min=0)
        L = U                                                    # H = U diag(s/(s+a)) U^T
        inv = 1 / (s[:, None, :] + alphas[None, :, None])
        w = s[:, None, :] * inv
        projection = Qc @ Ac.transpose(1, 2) @ U
    return L, w, projection, inv


def _spectral(A, b, Q, alphas, nb, inner):
    """Ridge with intercept and, for loo/loto, the best alpha per set."""
    G, m, _ = A.shape
    b = torch.broadcast_to(b, (G, m))
    bm = b.mean(dim=1, keepdim=True)
    L, w, projection, inv = _spectral_design(A, Q, alphas)
    Ly = torch.einsum("gmr,gm->gr", L, b - bm)
    pred = bm[:, None] + torch.einsum("gqr,gar->gaq", projection, inv * Ly[:, None])
    if inner not in ("loo", "loto"):
        return pred, None
    e = b[:, None] - (bm[:, None] + torch.einsum("gmr,gar->gam", L, w * Ly[:, None]))
    if inner == "loo":
        h = torch.einsum("gmr,gar->gam", L ** 2, w) + 1 / m
        return pred, (((e / (1 - h)) ** 2).mean(2)).argmin(1)
    nt = m // nb
    Lt = L.reshape(G, nt, nb, -1)
    H = torch.einsum("gtbr,gar,gtcr->gatbc", Lt, w, Lt) + 1 / m
    eye = torch.eye(nb, dtype=A.dtype, device=A.device)
    el = torch.linalg.solve(eye - H, e.reshape(G, len(alphas), nt, nb, 1))
    return pred, ((el ** 2).mean((2, 3, 4))).argmin(1)


def decode_loto_targets(F, sets, targets, *, lags, target, batch=64, alphas=ALPHAS):
    """Score target vectors on fixed sets, reusing the fits' feature decomposition.

    A Boolean mask for `target` selects which response vectors are residualized.
    A string applies the same response treatment to every vector.
    """
    Y = torch.as_tensor(targets, dtype=torch.float64, device=DEVICE)
    n_draws, n_trials, n_bins = Y.shape
    residual = (target == "residual" if isinstance(target, str)
                else torch.as_tensor(target, dtype=torch.bool, device=DEVICE)[:, None, None])
    features = torch.as_tensor(F, dtype=torch.float64, device=DEVICE)
    alpha = torch.as_tensor(alphas, dtype=torch.float64, device=DEVICE)
    eye = torch.eye(n_bins, dtype=Y.dtype, device=DEVICE)
    folds = _folds(n_trials)
    responses = []
    for train, test in folds:
        b, held = Y[:, train], Y[:, test]
        if not isinstance(residual, bool) or residual:
            means = b.mean(dim=1, keepdim=True) * residual
            b, held = b - means, held - means
        responses.append((b.flatten(1), held.flatten(1)))
    held = torch.cat([test for _, test in responses], dim=1)
    denominator = (held - held.mean(dim=1, keepdim=True)).square().sum(dim=1)
    scores = np.empty((n_draws, len(sets)))
    for i, units in enumerate(sets):
        X = lagged(features[:, :, units], lags)
        squared_errors = torch.zeros(n_draws, dtype=Y.dtype, device=DEVICE)
        for (train, test), (b, held) in zip(folds, responses):
            A, Q = X[train].flatten(0, 1), X[test].flatten(0, 1)
            mean, sd = A.mean(dim=0), A.std(dim=0, unbiased=False)
            sd = torch.where(sd == 0, 1, sd)
            A, Q = (A - mean) / sd, (Q - mean) / sd
            L, w, projection, inv = (x[0] for x in _spectral_design(A[None], Q[None], alpha))
            by_trial = L.reshape(len(train), n_bins, -1)
            H = torch.einsum("tbr,ar,tcr->atbc", by_trial, w, by_trial) + 1 / len(A)
            # The block matrices depend on the features and fold, so factor them once.
            block_inverse = torch.linalg.inv(eye - H)
            for start in range(0, n_draws, batch):
                ix = slice(start, start + batch)
                center = b[ix].mean(dim=1, keepdim=True)
                Ly = (b[ix] - center) @ L
                e = b[ix] - center - torch.einsum("mr,ar,dr->adm", L, w, Ly)
                rhs = e.reshape(len(alpha), len(Ly), len(train), n_bins).permute(0, 2, 3, 1)
                el = block_inverse @ rhs
                best = el.square().mean(dim=(1, 2)).argmin(dim=0)
                pred = center + (inv[best] * Ly) @ projection.T
                squared_errors[ix] += (held[ix] - pred).square().sum(dim=1)
        scores[:, i] = (1 - squared_errors / denominator).cpu().numpy()
    return scores


def decode_loto_selected(F, sets_by_draw, targets, n_locations, *, lags, target, alphas=ALPHAS):
    """Batch wheel fits when each target has its own selected neuron sets."""
    records = [(d, location, columns) for d, sets in enumerate(sets_by_draw) for location, columns in sets.items()]
    scores = np.full((len(targets), n_locations), np.nan)
    if not records:
        return scores
    F = lagged(torch.as_tensor(F, dtype=torch.float64, device=DEVICE), lags)
    Y = torch.as_tensor(targets, dtype=torch.float64, device=DEVICE)
    _, nt, nb = Y.shape
    n_units = F.shape[-1] // len(lags)
    offsets = np.arange(len(lags)) * n_units
    folds = _folds(nt)
    alpha = torch.as_tensor(alphas, dtype=F.dtype, device=DEVICE)
    width = len(records[0][2]) * len(lags)
    maximum = max(1, min(128, int(4e6 // (nt * nb * width))))
    for start in range(0, len(records), maximum):
        draws, locations, columns = zip(*records[start:start + maximum])
        columns = (np.stack(columns)[:, None] + offsets[None, :, None]).reshape(len(draws), width)
        X = F[:, :, columns].permute(2, 0, 1, 3)
        y = Y[list(draws)]
        pred, held = torch.empty_like(y), torch.empty_like(y)
        for train, test in folds:
            A, Q = X[:, train].flatten(1, 2), X[:, test].flatten(1, 2)
            mean, sd = A.mean(dim=1, keepdim=True), A.std(dim=1, keepdim=True, unbiased=False)
            sd = torch.where(sd == 0, 1, sd)
            A, Q = (A - mean) / sd, (Q - mean) / sd
            b, actual = y[:, train], y[:, test]
            if target == "residual":
                means = b.mean(dim=1, keepdim=True)
                b, actual = b - means, actual - means
            estimates, best = _spectral(A, b.flatten(1), Q, alpha, nb, "loto")
            pred[:, test] = estimates[torch.arange(len(draws), device=DEVICE), best].reshape(len(draws), len(test), nb)
            held[:, test] = actual
        squared_error = (held - pred).square().sum(dim=(1, 2))
        denominator = (held - held.mean(dim=(1, 2), keepdim=True)).square().sum(dim=(1, 2))
        scores[draws, locations] = (1 - squared_error / denominator).cpu().numpy()
    return scores


def decode(F, sets, y, inner="loo", lags=(0,), target="speed", shuffle=False, seed=0, alphas=ALPHAS,
           return_alpha=False, *, folds=None, standardize=True):
    F = np.asarray(F, np.float64)
    y = np.asarray(y, np.float64)
    nt, nb, n = F.shape
    folds = _folds(nt) if folds is None else folds
    if shuffle:
        y = y[np.random.default_rng(seed + 1).permutation(nt)]
    L = len(lags)
    if lags != (0,):
        F = lagged(F, lags)
        sets = [np.concatenate([np.asarray(s) + k * n for k in range(L)], axis=-1) for s in sets]
    Ft = torch.as_tensor(F, device=DEVICE)
    yt = torch.as_tensor(y, device=DEVICE)
    al = torch.as_tensor(alphas, dtype=torch.float64, device=DEVICE)
    out = np.full(len(sets), np.nan)
    best_alpha = np.full((len(sets), len(folds)), np.nan)
    sizes = np.array([np.shape(s)[-1] for s in sets])
    for p in np.unique(sizes):                                   # equal-size sets in one batch
        gi = np.flatnonzero(sizes == p)
        for c0 in range(0, len(gi), max(1, int(2e8 // (nt * nb * p * 8)))):
            g = gi[c0:c0 + max(1, int(2e8 // (nt * nb * p * 8)))]
            idx = torch.as_tensor(np.stack([sets[i] for i in g]), device=DEVICE)
            fixed = Ft[:, :, idx].permute(2, 0, 1, 3) if idx.ndim == 2 else None
            pred = torch.zeros(len(g), nt, nb, dtype=torch.float64, device=DEVICE)
            tgt = torch.zeros(nt, nb, dtype=torch.float64, device=DEVICE)
            for k, (tr, te) in enumerate(folds):
                X = fixed if fixed is not None else Ft[:, :, idx[:, k]].permute(2, 0, 1, 3)
                tr_t, te_t = torch.as_tensor(tr, device=DEVICE), torch.as_tensor(te, device=DEVICE)
                Xs = X
                if standardize:
                    Xtr = X[:, tr_t].reshape(len(g), -1, p)
                    mu, sd = Xtr.mean(1, keepdim=True), Xtr.std(1, unbiased=False, keepdim=True)
                    sd = torch.where(sd == 0, torch.ones_like(sd), sd)
                    Xs = (X - mu[:, None]) / sd[:, None]
                ytr = yt[tr_t]
                if target == "residual":
                    bmean = ytr.mean(0)
                    ytr = ytr - bmean
                    tgt[te_t] = yt[te_t] - bmean
                else:
                    tgt[te_t] = yt[te_t]
                A, b = Xs[:, tr_t].reshape(len(g), -1, p), ytr.reshape(-1)
                Qt = Xs[:, te_t].reshape(len(g), -1, p)
                if inner in ("loo", "loto"):
                    P, kb = _spectral(A, b, Qt, al, nb, inner)
                else:                                            # 4-fold CV over training trials
                    err = torch.zeros(len(g), len(alphas), dtype=torch.float64, device=DEVICE)
                    for j, (itr, ite) in enumerate(_folds(len(tr), seed=1, n_folds=4)):
                        a_tr, a_te = Xs[:, tr_t[itr]].reshape(len(g), -1, p), Xs[:, tr_t[ite]].reshape(len(g), -1, p)
                        b_tr, b_te = ytr[itr].reshape(-1), ytr[ite].reshape(-1)
                        err += ((_spectral(a_tr, b_tr, a_te, al, nb, None)[0] - b_te) ** 2).mean(2)
                    kb = err.argmin(1)
                    P = _spectral(A, b, Qt, al, nb, None)[0]
                best_alpha[g, k] = alphas[kb.cpu().numpy()]
                pred[:, te_t] = P[torch.arange(len(g)), kb].reshape(len(g), len(te), nb)
            r2 = 1 - ((tgt - pred) ** 2).sum((1, 2)) / ((tgt - tgt.mean()) ** 2).sum()
            out[g] = r2.cpu().numpy()
    return (out, best_alpha) if return_alpha else out


def bin_baseline(y):
    """R^2 of predicting each bin's wheel speed by its mean over the outer
    training trials (the stereotyped time course alone)."""
    y = np.asarray(y, np.float64)
    pred = np.zeros_like(y)
    for tr, te in _folds(len(y)):
        pred[te] = y[tr].mean(0)
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
