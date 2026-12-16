"""Rank repeatable positive transients in the gallery's balanced PETH groups."""

import numpy as np

from decode_v2 import BINARY
from mannwhitney_figure import balanced_peth_groups
from randomization_figure import ranked_contrast


PEAK_WINDOWS = {"stim": (0, 0.45), "choice": (-0.3, 0.3), "feedback": (0, 0.45)}


def sharpest_response(session, time, peths):
    """Find an early peak with a positive trial-level lift and subsequent decay."""
    levels, contrast = ranked_contrast(session)
    baseline = (time >= -1.15) & (time <= -0.5)
    late = (time >= 0.85) & (time <= 1.5)
    midpoint = (time[1:] + time[:-1]) / 2
    best = None
    for target in BINARY:
        start, stop = PEAK_WINDOWS[target]
        for masks, _ in balanced_peth_groups(session, target, levels, contrast):
            strata = [peths[target][mask] for mask in masks]
            strata = [trials[np.isfinite(trials).all(axis=1)] for trials in strata]
            strata = [trials for trials in strata if len(trials)]
            count = sum(map(len, strata))
            if count < 12:
                continue
            curve = np.mean([trials.mean(axis=0) for trials in strata], axis=0)
            candidate_peaks = np.flatnonzero((midpoint >= start) & (midpoint <= stop))
            if not len(candidate_peaks):
                continue
            paired = (curve[1:] + curve[:-1]) / 2
            peak = candidate_peaks[paired[candidate_peaks].argmax()]
            deltas = [trials[:, peak:peak + 2].mean(axis=1) - trials[:, baseline].mean(axis=1)
                      for trials in strata]
            fraction = np.mean([(delta > 0).mean() for delta in deltas])
            lift = paired[peak] - curve[baseline].mean()
            prominence = paired[peak] - curve[late].mean()
            typical_lift = np.mean([np.median(delta) for delta in deltas])
            if fraction < 0.6 or lift <= 0 or prominence < 0.4 * lift or typical_lift <= 0:
                continue
            score = fraction * min(typical_lift, prominence)
            if best is None or score > best["sharpness"]:
                best = dict(sharpness=score, sharp_target=target, sharp_peak_s=midpoint[peak],
                            sharp_trials=count, sharp_fraction_above_baseline=fraction,
                            sharp_peak_above_baseline=lift, sharp_peak_above_late=prominence)
    return best
