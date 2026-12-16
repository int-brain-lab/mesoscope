"""Join conditional decoder tests to the report's matched map observations."""
import numpy as np
import pandas as pd
from scipy.stats import chi2
from statsmodels.stats.multitest import multipletests

from decode_v2 import TARGETS
from null_targets import ROOT, NullCatalog
from sessions import session_files


MAP_NULL_DRAWS = 100
MAP_FDR = 0.01


def decoder_nulls(scores, modality, method):
    """Require a completed null result file for each plotted observation."""
    meso = modality == "meso"
    location = "hex" if meso else "pid"
    keys = ["target", "session", location]
    catalog = NullCatalog("meso" if meso else "bwm")
    paths = session_files(modality, report=True)
    base = ROOT / "significance" / "decoding" / modality / method
    frames, missing = [], []
    for (target, session), subset in scores.groupby(["target", "session"], sort=False):
        source_hash = catalog.donors[session]["fingerprint"][:12]
        for stem in ([paths[session][0].stem] if meso else subset.pid.unique()):
            name = f"{stem}_{MAP_NULL_DRAWS}_{source_hash}_{catalog.fingerprint[:12]}.pqt"
            path = base / target / name
            if not path.is_file():
                missing.append(path)
                continue
            frame = pd.read_parquet(path)
            if not frame.empty:
                frames.append(frame.rename(columns={"location": location}))
    if missing:
        raise FileNotFoundError(f"{modality}/{method}: {len(missing)} decoder null files pending. First: {missing[0]}")
    tests = pd.concat(frames, ignore_index=True)
    merged = scores.merge(tests[keys + ["statistic", "p", "draws", "status"]], on=keys,
                          how="left", validate="one_to_one", indicator=True)
    if merged["_merge"].ne("both").any():
        raise ValueError(f"{modality}/{method}: missing decoder null rows for matched map observations.")
    finite = np.isfinite(merged.statistic)
    np.testing.assert_allclose(merged.loc[finite, "statistic"], merged.loc[finite, method], atol=1e-7, rtol=0,
                               err_msg=f"{modality}/{method}: decoder nulls use different observed scores")
    valid = merged.status.eq("ok")
    if not (merged.p.notna().eq(valid).all() and merged.draws[valid].eq(MAP_NULL_DRAWS).all()
            and merged.p[valid].between(1 / (MAP_NULL_DRAWS + 1), 1).all()):
        raise ValueError(f"{modality}/{method}: invalid decoder null summaries.")
    return merged.drop(columns="_merge")


def map_significance(observations, modality):
    """Apply Fisher's method within bins and BH within each modality and target."""
    meso = modality == "meso"
    location = "hex" if meso else "pid"
    keys = ["target", location]
    valid = observations.loc[observations.p.notna(), keys + ["p"]].copy()
    valid["log_p"] = np.log(valid.p)
    summary = valid.groupby(keys).agg(n_tests=("p", "size"), log_p_sum=("log_p", "sum"))
    summary["combined_p"] = chi2.sf(-2 * summary.log_p_sum, 2 * summary.n_tests)
    if meso:
        summary.loc[summary.n_tests.lt(2), "combined_p"] = np.nan
    else:
        if summary.n_tests.gt(1).any():
            raise ValueError("Expected one test per probe and target.")
        summary["combined_p"] = valid.set_index(keys).p
    summary["adjusted_p"] = np.nan
    for target in TARGETS:
        tested = summary.combined_p.notna() & (summary.index.get_level_values("target") == target)
        if tested.any():
            summary.loc[tested, "adjusted_p"] = multipletests(
                summary.loc[tested, "combined_p"], method="fdr_bh"
            )[1]
    summary["significant"] = summary.adjusted_p.le(MAP_FDR)
    return summary.drop(columns="log_p_sum").reset_index()
