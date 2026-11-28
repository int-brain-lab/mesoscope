"""GPU (torch) versions of common.decode_binary / common.decode_wheel,
batched over many neuron sets of one session.

Same procedure, folds and hyper-parameter grids as the scikit-learn
versions, so scores agree up to solver tolerance:

decode_binary: outer StratifiedKFold(5, shuffle, seed); features
standardised on the outer training set; inside it,
LogisticRegressionCV-style selection of C over Cs by 3-fold (unshuffled
StratifiedKFold) balanced accuracy; L2 logistic regression with
class_weight='balanced' (objective C * sum(sw * logloss) + ||w||^2 / 2,
intercept unpenalised) refit on the outer training set with the best C;
balanced accuracy of the pooled outer-test predictions by default, or
ROC-AUC of pooled held-out decision scores when requested.

decode_wheel: outer KFold(5, shuffle, seed) over trials; features
standardised on the training rows; ridge penalty chosen by exact
leave-one-out error (as RidgeCV with cv=None) over alphas; R^2 of the
pooled outer-test predictions.

Batching: a session's features F (n_trials, n_neurons) stay on the GPU;
each neuron set (one hex bin, or a random draw from it) is a row of an
index matrix padded with a zero column, so sets of different size are
solved together (a zero column standardises to zero and gets zero weight,
which leaves the fit unchanged - the same as the reference dropping
constant columns). For one set all 5 folds x (3 inner + 1 outer fit) x
len(Cs) logistic fits are solved at once by batched Newton steps; sets are
grouped into chunks bounded by GPU memory. Folds depend only on the labels
and are computed once per label vector.

Fold-specific sets: a set may also be an int array (n_folds, p), one index
row per outer fold (e.g. neurons selected on that fold's training trials,
see selection.py); outer_train() gives the training masks to select on.
"""
from functools import lru_cache

import numpy as np
import torch

CS = np.logspace(-4, 1, 6)
ALPHAS = np.logspace(-1, 5, 7)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_ELEMS = 1.5e8  # per chunk: bound on the largest intermediate (floats)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _gather(F, sets):
    """F (N, n) tensor, sets: list of index arrays -> (G, N, pmax) with zero
    padding, plus the number of non-constant columns per set. Fold-specific
    sets (all (n_folds, p) arrays) give (G, n_folds, N, p) and the smallest
    number of non-constant columns over folds."""
    if np.ndim(sets[0]) == 2:
        idx = torch.as_tensor(np.stack(sets), device=F.device)         # (G, k, p)
        X = F[:, idx].permute(1, 2, 0, 3)                              # (G, k, N, p)
        return X, (X.std(2) > 0).sum(2).min(1).values
    pmax = max(len(s) for s in sets)
    pad = F.shape[1]
    idx = np.full((len(sets), pmax), pad)
    for g, s in enumerate(sets):
        idx[g, :len(s)] = s
    Fz = torch.cat([F, torch.zeros(F.shape[0], 1, dtype=F.dtype, device=F.device)], 1)
    X = Fz[:, torch.as_tensor(idx, device=F.device)].permute(1, 0, 2)  # (G, N, pmax)
    n_var = (X.std(1) > 0).sum(1)
    return X, n_var


def _size(s):
    """Number of neurons in a set; fold-specific sets count once per fold."""
    return np.shape(s)[-1] * (np.shape(s)[0] if np.ndim(s) == 2 else 1)


def _chunks(sets, cost):
    """Greedy chunks of set indices (sorted by size) with sum of cost(pmax) per set bounded."""
    order = np.argsort([_size(s) for s in sets], kind="stable")
    chunks, cur = [], []
    for g in order:
        p = _size(sets[g])
        if cur and (len(cur) + 1) * cost(p) > MAX_ELEMS:
            chunks.append(cur)
            cur = []
        cur.append(g)
    if cur:
        chunks.append(cur)
    return chunks


def _standardise(X, train):
    """X (G, N, p) or fold-specific (G, k, N, p) float64, train (k, N) bool
    -> (G, k, N, p): standardised on each fold's training rows (population
    sd, sd 0 -> 1, as StandardScaler)."""
    if X.dim() == 3:
        X = X[:, None]
    w = train.to(X.dtype)[..., None]
    if train.ndim == 2:
        w = w[None]                                            # shared (1, k, N, 1)
    n = w.sum(2, keepdim=True)
    mu = (X * w).sum(2, keepdim=True) / n                      # (G, k, 1, p)
    sd = (((X - mu) ** 2) * w).sum(2, keepdim=True).div(n).sqrt()
    sd = torch.where(sd == 0, torch.ones_like(sd), sd)
    return (X - mu) / sd


# ---------------------------------------------------------------------------
# logistic regression
# ---------------------------------------------------------------------------
def _newton_logreg(Xa, y, sw, lam, pen, n_iter=50, tol=1e-6):
    """Batched L2 logistic regression, K fits per design matrix.

    Xa: (B, N, P) features incl. intercept column; y: (N,) or (B, N); sw: (B, K, N)
    sample weights (0 = not in this fit's training set); lam: (K,) = 1 / C;
    pen: (P,) 1 for penalised coefficients, 0 for the intercept.
    Minimises sum(sw * logloss) + lam/2 ||w||^2. Returns theta (B, K, P).
    """
    B, N, P = Xa.shape
    K = sw.shape[1]
    if y.ndim == 2:
        y = y[:, None, :]
    theta = torch.zeros(B, K, P, device=Xa.device, dtype=Xa.dtype)
    reg = lam[:, None] * pen[None, :]                           # (K, P)
    ridge = torch.diag_embed(reg + 1e-8)                        # (K, P, P)

    def loss(th):
        z = torch.einsum("bnp,bkp->bkn", Xa, th)
        ll = torch.nn.functional.softplus(z) - y * z
        return (sw * ll).sum(2) + 0.5 * (reg * th ** 2).sum(2)

    f = loss(theta)
    for _ in range(n_iter):
        z = torch.einsum("bnp,bkp->bkn", Xa, theta)
        s = torch.sigmoid(z)
        g = torch.einsum("bnp,bkn->bkp", Xa, sw * (s - y)) + reg * theta
        Wt = sw * s * (1 - s)
        H = torch.einsum("bnp,bkn,bnq->bkpq", Xa, Wt, Xa) + ridge
        L, info = torch.linalg.cholesky_ex(H)
        if bool(info.any()):
            step = torch.linalg.solve(H, g[..., None])[..., 0]
        else:
            step = torch.cholesky_solve(g[..., None], L)[..., 0]
        t = torch.ones(B, K, 1, device=Xa.device, dtype=Xa.dtype)
        for _ in range(20):  # backtracking: halve the step where the loss went up
            f_new = loss(theta - t * step)
            bad = f_new > f + 1e-7 * f.abs()
            if not bad.any():
                break
            t = torch.where(bad[..., None], t / 2, t)
        theta = theta - t * step
        f = loss(theta)
        if (t * step).abs().max() < tol:
            break
    return theta


@lru_cache(maxsize=64)
def _binary_folds(y_bytes, n, seed, n_folds):
    """Masks for the outer folds and the 3 inner + 1 refit per outer fold:
    train (k, N); weights (k, 4, N) (class_weight='balanced' from the outer
    training set, 0 outside the fit); test (k, 4, N)."""
    from sklearn.model_selection import StratifiedKFold
    y = np.frombuffer(y_bytes, dtype=np.int64)
    Z = np.zeros((n, 1))
    return _binary_fold_arrays(y, list(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(Z, y)))


def _binary_fold_arrays(y, folds):
    from sklearn.model_selection import StratifiedKFold
    n_folds, n = len(folds), len(y)
    Z = np.zeros((n, 1))
    train = np.zeros((n_folds, n), bool)
    W = np.zeros((n_folds, 4, n))
    test = np.zeros((n_folds, 4, n), bool)
    for k, (tr, te) in enumerate(folds):
        train[k, tr] = True
        inner = list(StratifiedKFold(3).split(Z[tr], y[tr]))
        cnt = np.bincount(y[tr], minlength=2)
        for j, (sub, tst) in enumerate([(tr[a], tr[b]) for a, b in inner] + [(tr, te)]):
            W[k, j, sub] = len(tr) / (2 * cnt[y[sub]])
            test[k, j, tst] = True
    return train, W, test


def outer_train(y, seed=0, n_folds=5):
    """Outer-fold training masks (n_folds, n_trials) used by decode_binary."""
    y = np.asarray(y).astype(np.int64)
    return _binary_folds(y.tobytes(), len(y), seed, n_folds)[0]


def outer_train_wheel(nt, nb, seed=0, n_folds=5):
    """Outer-fold training masks (n_folds, nt * nb) used by decode_wheel."""
    return _trial_folds(nt, nb, seed, n_folds)


def _bal_acc(y, pred, mask):
    """Balanced accuracy over the last axis restricted to mask; y (N,)."""
    acc = 0
    for c in (0, 1):
        m = mask & (y == c)
        acc = acc + ((pred == c) & m).sum(-1) / m.sum(-1).clamp(min=1)
    return acc / 2


def _pooled_auc(y, decision):
    """ROC-AUC over out-of-fold decision scores, using mean ranks for ties."""
    from scipy.stats import rankdata

    ranks = rankdata(decision, axis=-1)
    positive = y == 1
    n_pos = positive.sum()
    n_neg = len(y) - n_pos
    return (ranks[:, positive].sum(axis=-1) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def decode_binary(F, sets, y, seed=0, n_folds=5, Cs=CS, dtype=torch.float32, dual=True,
                  *, roc_auc=False, folds=None, standardize=True):
    """Cross-validated balanced accuracy or ROC-AUC for each neuron set.

    F: (n_trials, n_neurons) array or tensor; sets: list of index arrays
    into the neuron axis; y: (n_trials,) binary labels. Returns (len(sets),).
    """
    y = np.asarray(y).astype(np.int64)
    if folds is not None:
        n_folds = len(folds)
    out = np.full(len(sets), np.nan)
    if np.bincount(y, minlength=2).min() < n_folds or not sets:
        return out
    N, nC = len(y), len(Cs)
    plans = _binary_folds(y.tobytes(), N, seed, n_folds) if folds is None else _binary_fold_arrays(y, folds)
    train, W, test = (torch.as_tensor(a, device=DEVICE) for a in plans)
    sw = W.to(dtype).repeat_interleave(nC, 1)                   # (k, 4 nC, N)
    test_k = test.repeat_interleave(nC, 1)
    lam = torch.as_tensor(np.tile(1 / np.asarray(Cs), 4), dtype=dtype, device=DEVICE)
    yt = torch.as_tensor(y, device=DEVICE)
    yf = yt.to(dtype)
    F = torch.as_tensor(F, dtype=torch.float64, device=DEVICE)
    K = 4 * nC
    cost = lambda p: n_folds * K * max(N * (min(p, N) + 1), (min(p, N) + 1) ** 2)  # noqa: E731
    for chunk in _chunks(sets, cost):
        X, n_var = _gather(F, [sets[g] for g in chunk])
        G, p = X.shape[0], X.shape[-1]
        Xo = _standardise(X, train) if standardize else X[:, None].expand(-1, n_folds, -1, -1)
        if p > N and dual:
            # more neurons than trials: the L2-penalised weights lie in the row space of the
            # (standardised) trials, so the fit on U S (N columns, X = U S V^T) has the same
            # penalty and the same predictions as the fit on X
            U, S, _ = torch.linalg.svd(Xo, full_matrices=False)
            Xo = U * S[..., None, :]
            p = Xo.shape[-1]
        Xo = Xo.to(dtype)
        Xa = torch.cat([Xo, torch.ones(G, n_folds, N, 1, dtype=dtype, device=DEVICE)], 3)
        Xa = Xa.reshape(G * n_folds, N, p + 1)
        pen = torch.ones(p + 1, dtype=dtype, device=DEVICE)
        pen[-1] = 0
        swb = sw.repeat(G, 1, 1)                                 # (G k, K, N)
        theta = _newton_logreg(Xa, yf, swb, lam, pen)
        decision = torch.einsum("bnp,bkp->bkn", Xa, theta).view(G, n_folds, 4, nC, N)
        pred = (decision > 0).long()
        score = _bal_acc(yt, pred, test_k.view(1, n_folds, 4, nC, N))      # (G, k, 4, nC)
        best = score[:, :, :3].mean(2).argmax(2)  # first maximum = smallest C on ties, as sklearn
        held_out = decision if roc_auc else pred
        final = torch.gather(held_out[:, :, 3], 2, best[:, :, None, None].expand(G, n_folds, 1, N))[:, :, 0]
        pooled = final.masked_fill(~test[:, 3], 0).sum(1)       # (G, N): each trial tested once
        if roc_auc:
            metric = _pooled_auc(y, pooled.cpu().numpy())
        else:
            metric = _bal_acc(yt, pooled, torch.ones_like(pooled, dtype=torch.bool)).cpu().numpy()
        out[chunk] = np.where(n_var.cpu().numpy() > 0, metric, np.nan)
    return out


def decode_binary_targets(F, sets_by_draw, labels, n_locations, seed=0, n_folds=5, Cs=CS):
    """Batch nested logistic fits across draws with independently stratified folds."""
    from collections import defaultdict
    from scipy.stats import rankdata

    labels = np.asarray(labels, dtype=np.int64)
    n_draws, N = labels.shape
    fit = defaultdict(list)
    plans = {}
    for i, (y, sets) in enumerate(zip(labels, sets_by_draw)):
        if not sets or np.bincount(y, minlength=2).min() < n_folds:
            continue
        plans[i] = _binary_folds(y.tobytes(), N, seed, n_folds)
        for location, columns in sets.items():
            fit[len(columns)].append((i, location, columns))
    out = np.full((n_draws, n_locations), np.nan)
    if not fit:
        return out
    F = torch.as_tensor(F, dtype=torch.float64, device=DEVICE)
    nC = len(Cs)
    lam = torch.as_tensor(np.tile(1 / np.asarray(Cs), 4), dtype=torch.float32, device=DEVICE)
    for p, records in fit.items():
        width = min(p, N) + 1
        cost = n_folds * 4 * nC * max(N * width, width ** 2)
        maximum = max(1, min(128, int(MAX_ELEMS // (2 * cost))))
        pen = torch.ones(width, dtype=torch.float32, device=DEVICE)
        pen[-1] = 0
        for start in range(0, len(records), maximum):
            draws, locations, cols = zip(*records[start:start + maximum])
            G = len(draws)
            train, weights, test = (torch.as_tensor(np.stack(x), device=DEVICE)
                                    for x in zip(*(plans[i] for i in draws)))
            X = F[:, np.stack(cols)].permute(1, 0, 2)
            X = _standardise(X, train)
            if p > N:
                U, S, _ = torch.linalg.svd(X, full_matrices=False)
                X = U * S[..., None, :]
            X = X.to(torch.float32)
            Xa = torch.cat((X, torch.ones_like(X[..., :1])), dim=3).reshape(G * n_folds, N, width)
            weights = weights.to(X.dtype).flatten(0, 1).repeat_interleave(nC, dim=1)
            y = np.take(labels, draws, axis=0)
            yt = torch.as_tensor(y, device=DEVICE)
            yf = yt.to(X.dtype).repeat_interleave(n_folds, dim=0)
            theta = _newton_logreg(Xa, yf, weights, lam, pen)
            decision = torch.einsum("bnp,bkp->bkn", Xa, theta).view(G, n_folds, 4, nC, N)
            accuracy = _bal_acc(yt[:, None, None, None], (decision > 0).long(), test[:, :, :, None])
            best = accuracy[:, :, :3].mean(2).argmax(2)
            held = torch.gather(decision[:, :, 3], 2, best[:, :, None, None].expand(G, n_folds, 1, N))[:, :, 0]
            pooled = held.masked_fill(~test[:, :, 3], 0).sum(1).cpu().numpy()
            ranks = rankdata(pooled, axis=-1)
            positive = y.sum(axis=1)
            auc = ((ranks * y).sum(axis=1) - positive * (positive + 1) / 2) / (positive * (N - positive))
            out[draws, locations] = auc
    return out


# ---------------------------------------------------------------------------
# ridge regression of wheel speed
# ---------------------------------------------------------------------------
@lru_cache(maxsize=64)
def _trial_folds(nt, nb, seed, n_folds):
    from sklearn.model_selection import KFold
    trial = np.repeat(np.arange(nt), nb)
    return np.stack([np.isin(trial, tr) for tr, _ in
                     KFold(n_folds, shuffle=True, random_state=seed).split(np.arange(nt))])


def decode_wheel(F, sets, y, seed=0, n_folds=5, alphas=ALPHAS):
    """Cross-validated R^2 for each neuron set.

    F: (n_trials, n_bins, n_neurons); y: (n_trials, n_bins). Returns (len(sets),).
    """
    out = np.full(len(sets), np.nan)
    if not sets:
        return out
    nt, nb, nn = F.shape
    n = nt * nb
    F = torch.as_tensor(np.asarray(F).reshape(n, nn) if not torch.is_tensor(F) else F.reshape(n, nn),
                        dtype=torch.float64, device=DEVICE)
    yf = torch.as_tensor(np.asarray(y, np.float64).reshape(-1), device=DEVICE)
    train = torch.as_tensor(_trial_folds(nt, nb, seed, n_folds), device=DEVICE)
    al = torch.as_tensor(alphas, dtype=torch.float64, device=DEVICE)
    cost = lambda p: n * max(p + 1, 2 * len(alphas)) + 2 * (p + 1) ** 2  # noqa: E731
    for chunk in _chunks(sets, cost):
        X, n_var = _gather(F, [sets[g] for g in chunk])          # (G, n, p)
        G = X.shape[0]
        pred = torch.empty(G, n, dtype=torch.float64, device=DEVICE)
        for k in range(n_folds):
            itr = train[k]
            Xs = _standardise(X[:, k] if X.dim() == 4 else X, itr[None])[:, 0]  # (G, n, p)
            A, b = Xs[:, itr], yf[itr]
            Am, bm = A.mean(1, keepdim=True), b.mean()
            Ac, bc = A - Am, b - bm
            s, V = torch.linalg.eigh(Ac.transpose(1, 2) @ Ac)
            s = s.clamp(min=0)
            Z = Ac @ V                                           # (G, ntr, p)
            zy = torch.einsum("gnp,n->gp", Z, bc)
            inv = 1 / (s[:, None, :] + al[None, :, None])        # (G, n_alpha, p)
            yhat = bm + torch.einsum("gnp,gap->gan", Z, inv * zy[:, None])
            h = torch.einsum("gnp,gap->gan", Z ** 2, inv) + 1 / A.shape[1]
            loo = (((b - yhat) / (1 - h)) ** 2).mean(2)          # (G, n_alpha)
            kbest = loo.argmin(1)
            w = torch.einsum("gpq,gq->gp", V, inv[torch.arange(G), kbest] * zy)
            pred[:, ~itr] = torch.einsum("gnp,gp->gn", Xs[:, ~itr] - Am, w) + bm
        r2 = 1 - ((yf - pred) ** 2).sum(1) / ((yf - yf.mean()) ** 2).sum()
        r2 = torch.where(n_var > 0, r2, torch.full_like(r2, float("nan")))
        out[chunk] = r2.cpu().numpy()
    return out
