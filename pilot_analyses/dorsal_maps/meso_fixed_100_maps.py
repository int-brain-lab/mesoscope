"""Build Figure 1-style maps after fixing mesoscope decoder size at 100 neurons."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import bin_neurons, feature_dir
from decode_v2 import (BINARY, OUT_V2, REPORT_HEX_MIN_NEURONS, REPORT_HEX_SIZE, TARGETS, apply_coverage,
                       decode_sets, sample_decoder_units, valid_neurons)
from maps import draw_map_grid
from maps_v2 import (CHANCE, REPORT_CMAP, REPORT_FIGURES, ROW_NAME, ROWS, SUBJ, TITLE,
                     load_matched_modality, locate_decoding, map_panels, score_norm)
from sessions import load_session


SAMPLE_SIZE = 100
SEED = 42
STEM = "decoding_meso_fixed_100"
OUTPUT = OUT_V2 / STEM
KEYS = ["target", "session", "hex"]


def score_session(sid, reference):
    features = apply_coverage(sid, load_session([feature_dir("meso") / f"{sid}.npz"]), "meso")
    n_trials = len(features["choice"])
    if not reference.n_trials.eq(n_trials).all():
        raise ValueError(f"{sid}: retained trials differ from the reference.")
    keys = bin_neurons(features["xyz"], size=REPORT_HEX_SIZE)
    pools = {key: np.flatnonzero(keys == key) for key in reference.hex.unique()}
    groups = {target: data.sort_values("hex") for target, data in reference.groupby("target")}
    sets = dict.fromkeys(TARGETS, ())
    for target, data in groups.items():
        valid = valid_neurons(features, target)
        sets[target] = []
        for row in data.itertuples():
            pool = pools[row.hex]
            candidates = pool[valid[pool]]
            if len(candidates) != row.n_neurons or len(candidates) < max(SAMPLE_SIZE, REPORT_HEX_MIN_NEURONS):
                raise ValueError(f"{sid} {target} {row.hex}: decoder candidate count differs from the reference.")
            sets[target].append(sample_decoder_units(pool, candidates, SAMPLE_SIZE, seed=SEED,
                                                     session=sid, location=row.hex))
    scores = decode_sets(features, sets)
    return pd.concat([data[KEYS + ["n_trials"]].assign(
        n_candidates=data.n_neurons, n_neurons=SAMPLE_SIZE, score=scores[target],
        sampled_units=[sample.tolist() for sample in sets[target]], seed=SEED)
        for target, data in groups.items()], ignore_index=True)


def score_cohort(reference):
    checkpoints = OUTPUT / "sessions"
    checkpoints.mkdir(parents=True, exist_ok=True)
    groups = reference.groupby("session", sort=True)
    frames = []
    for i, (sid, data) in enumerate(groups, 1):
        path = checkpoints / f"{sid}_seed{SEED}.pqt"
        cached = path.is_file()
        scores = pd.read_parquet(path) if cached else score_session(sid, data)
        comparison = data[KEYS + ["n_trials", "n_neurons"]].merge(
            scores, on=KEYS, how="outer", validate="one_to_one", suffixes=("_ref", ""), indicator=True)
        if (not comparison._merge.eq("both").all() or not comparison.n_trials.eq(comparison.n_trials_ref).all()
                or not comparison.n_neurons_ref.eq(comparison.n_candidates).all()
                or not comparison.n_neurons.eq(SAMPLE_SIZE).all()):
            raise ValueError(f"{sid}: checkpoint and current decoding cohort differ.")
        if not cached:
            staged = path.with_suffix(".tmp")
            scores.to_parquet(staged, index=False)
            staged.replace(path)
        frames.append(scores)
        if not cached and (i == 1 or i % 10 == 0 or i == groups.ngroups):
            print(f"{i}/{groups.ngroups} sessions scored", flush=True)
    scores = pd.concat(frames, ignore_index=True)
    scores.to_parquet(OUTPUT / "session_bin_scores.pqt", index=False)
    return scores


def render(scores):
    if not np.isfinite(scores.score).all():
        raise ValueError("At least one fixed-size decoder was unscorable.")
    observed = scores.assign(animal=scores.session.map(SUBJ))
    if observed.animal.isna().any():
        raise ValueError("Missing mesoscope animal metadata.")
    bins = observed.groupby(["target", "hex"], as_index=False).agg(
        mean_score=("score", "mean"), n_sessions=("session", "nunique"), n_animals=("animal", "nunique"))
    bins.to_csv(OUTPUT / "bin_means.csv", index=False)
    tables = {"meso": scores}
    for modality in ROWS[1:]:
        bwm, _ = load_matched_modality(modality)
        tables[modality] = locate_decoding(bwm, modality).rename(columns={"all": "score"})
    panels = map_panels(tables, "score")
    norms = [score_norm([panels["meso"][i][1], *(panels[m][i]["v"] for m in ROWS[1:])], CHANCE[target])
             for i, target in enumerate(TARGETS)]
    names = {**ROW_NAME, "meso": "Mesoscope · 100 neurons"}
    fig = draw_map_grid(panels, [TITLE[target] for target in TARGETS],
                        ["ROC-AUC" if target in BINARY else "$R^2$" for target in TARGETS],
                        norms, rows=ROWS, row_names=names, size=REPORT_HEX_SIZE,
                        cmap=plt.get_cmap(REPORT_CMAP),
                        cbar_ticks=[np.linspace(norm.vmin, norm.vmax, 3) for norm in norms], cbar_format="%.2f")
    fig.text(0.5, 0.00, f"Mesoscope hexagons average eligible sessions ({scores.session.nunique()} in the cohort). "
             f"One seeded draw of {SAMPLE_SIZE} neurons per session-bin and target.\n"
             f"Session-bins require at least {max(SAMPLE_SIZE, REPORT_HEX_MIN_NEURONS)} valid neurons. "
             "Opacity reaches full at four animals.\n"
             "BWM rows use all eligible probe neurons. Maps show raw held-out scores.",
             ha="center", va="top", fontsize=6)
    path = REPORT_FIGURES / STEM
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    staged = path.with_suffix(".tmp.png")
    fig.savefig(staged, bbox_inches="tight", dpi=300)
    staged.replace(path.with_suffix(".png"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-only", action="store_true", help="Save decoder scores without plotting.")
    args = parser.parse_args()
    reference, _ = load_matched_modality("meso")
    scores = score_cohort(reference)
    if not args.score_only:
        render(scores)


if __name__ == "__main__":
    main()
