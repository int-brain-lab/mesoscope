"""Single-neuron wheel correlations with a whole-trial moving-block bootstrap."""
import numpy as np
import torch

from gpu_decode import DEVICE

N_BOOT = 3000
BLOCK_TRIALS = 10


def bootstrap_weights(n_trials, *, seed, n_boot=N_BOOT, block=BLOCK_TRIALS):
    """First row represents the original sample, subsequent rows resample trials."""
    rng = np.random.default_rng(seed)
    starts = rng.integers(n_trials - block + 1, size=(n_boot, (n_trials + block - 1) // block))
    indices = (starts[..., None] + np.arange(block)).reshape(n_boot, -1)[:, :n_trials]
    weights = np.ones((n_boot + 1, n_trials), dtype=np.float32)
    for i, draw in enumerate(indices, start=1):
        weights[i] = np.bincount(draw, minlength=n_trials)
    return weights


def wheel_tuning(activity, speed, *, seed=0, n_boot=N_BOOT, min_trials=50):
    """Return (r, lower CI, upper CI) per unit for raw and trial-specific speed."""
    targets = ("wheel", "wheel_trial")
    result = {target: np.full((len(activity), 3), np.nan) for target in targets}
    trials = np.isfinite(speed).all(axis=1)
    if trials.sum() < min_trials:
        return result
    y = speed[trials].astype(np.float32)
    y -= y.mean()
    x = activity[:, trials].astype(np.float32)
    good = np.flatnonzero(np.isfinite(x).all(axis=(1, 2)))
    w = torch.as_tensor(bootstrap_weights(len(y), seed=seed, n_boot=n_boot), device=DEVICE)
    yt = torch.as_tensor(y, device=DEVICE)
    sum_y = w @ yt
    sum_y2 = w @ yt.square().sum(dim=1)
    n, k = y.shape
    for ids in np.array_split(good, max(1, (len(good) + 127) // 128)):
        if not len(ids):
            continue
        a = x[ids]
        a -= a.mean(axis=(1, 2), keepdims=True)
        xt = torch.as_tensor(a, device=DEVICE).transpose(0, 1)
        sum_x = (w @ xt.reshape(n, -1)).reshape(len(w), -1, k)
        sum_x2 = w @ xt.square().sum(dim=2)
        sum_xy = w @ (xt * yt[:, None, :]).sum(dim=2)
        for target, sx, sy, count in (
            ("wheel", sum_x.sum(dim=2, keepdim=True), sum_y.sum(dim=1, keepdim=True), n * k),
            ("wheel_trial", sum_x, sum_y, n),
        ):
            vx = sum_x2 - sx.square().sum(dim=2) / count
            vy = sum_y2 - sy.square().sum(dim=1) / count
            cov = sum_xy - (sx * sy[:, None, :]).sum(dim=2) / count
            r = torch.where((vx > 0) & (vy[:, None] > 0),
                            cov / (vx * vy[:, None]).clamp(min=0).sqrt(), torch.nan).clamp(-1, 1)
            r = r.cpu().numpy()
            valid = np.isfinite(r[0]) & (np.isfinite(r[1:]).sum(axis=0) >= 0.95 * n_boot)
            if target == "wheel":
                valid &= np.ptp(a, axis=(1, 2)) > 0
            else:
                valid &= (np.ptp(a, axis=1) > 0).any(axis=1) & (np.ptp(y, axis=0) > 0).any()
            if valid.any():
                intervals = np.nanpercentile(r[1:, valid], [2.5, 97.5], axis=0)
                result[target][ids[valid]] = np.column_stack((r[0, valid], intervals.T))
    return result
