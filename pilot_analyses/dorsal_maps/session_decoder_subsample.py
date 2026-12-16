"""Score and plot fixed-size, random mesoscope hexagon decoders and their nulls."""

import argparse

import numpy as np
import pandas as pd

from common import feature_dir
from decode_v2 import OUT_V2, TARGETS, apply_coverage
from decoder_map_significance import MAP_NULL_DRAWS
from null_significance import decoding
from null_targets import NullCatalog
from session_decoder_maps import load_scores, plot
from sessions import load_session


SAMPLE_SIZE = 100
SEED = 42


def score_sessions(sessions, *, batch=8):
    reference = load_scores(sessions)
    catalog = NullCatalog("meso")
    output = OUT_V2 / "session_decoder_maps" / f"n{SAMPLE_SIZE}_seed{SEED}"
    rows = []
    for sid in sessions:
        source = catalog.session(sid)
        view = source.view()
        features = apply_coverage(sid, load_session([feature_dir("meso") / f"{sid}.npz"]), "meso")
        source.validate(features, view)
        n_trials = len(features["choice"])
        for target in TARGETS:
            folder = output / target
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{sid}_{MAP_NULL_DRAWS}_{source.fingerprint[:12]}_{catalog.fingerprint[:12]}.pqt"
            if path.exists():
                scored = pd.read_parquet(path)
            else:
                partial = path.with_suffix(".partial.npz")
                scored = decoding(features, source, view, target, MAP_NULL_DRAWS, batch, "meso", sid, "all",
                                  checkpoint=partial, sample_size=SAMPLE_SIZE, sample_seed=SEED)
                scored = scored.rename(columns={"location": "hex"}).assign(session=sid, target=target)
                staged = path.with_suffix(".tmp")
                scored.to_parquet(staged, index=False)
                staged.replace(path)
                partial.unlink(missing_ok=True)
            want = reference.loc[reference.session.eq(sid) & reference.target.eq(target)].set_index("hex")
            indexed = scored.set_index("hex")
            if not indexed.index.is_unique or not want.index.isin(indexed.index).all():
                raise ValueError(f"{sid} {target}: missing or duplicate hexagon results.")
            scored = indexed.loc[want.index].reset_index()
            np.testing.assert_array_equal(scored.n_candidates, want.n_neurons)
            if not want.n_trials.eq(n_trials).all():
                raise ValueError(f"{sid} {target}: retained trials differ from the all-neuron scores.")
            if not scored.n_neurons.eq(SAMPLE_SIZE).all() or not np.isfinite(scored.statistic).all():
                raise ValueError(f"{sid} {target}: incomplete fixed-size decoder scores.")
            rows.append(scored.assign(all=scored.statistic, n_trials=n_trials))
            print(f"{sid[:8]} {target}: {len(scored)} scores, {scored.p.notna().sum()} valid null tests",
                  flush=True)
    scores = pd.concat(rows, ignore_index=True)
    scores.to_parquet(output / ("scores_" + "_".join(s[:8] for s in sessions) + ".pqt"), index=False)
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", nargs="+", help="Matched mesoscope session UUIDs in figure row order")
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive.")
    records = score_sessions(args.sessions, batch=args.batch)
    for shaded in (False, True):
        plot(args.sessions, mask_nonsignificant=shaded, sampled_scores=records, sample_size=SAMPLE_SIZE)
