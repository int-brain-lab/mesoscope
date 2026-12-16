"""Load unit-level p-values from the report's conditional null catalog."""
import numpy as np
import pandas as pd

from common import ALPHA
from decode_v2 import BINARY, TARGETS
from null_targets import N_DRAWS, ROOT, NullCatalog
from sessions import session_files

POOLED_CCU_VERSION = "pooled_direction_v1"
UNSTRATIFIED_U_VERSION = "unstratified_u_v1"
UNSTRATIFIED_ALPHA = 0.001


def unit_tuning_dir(root, modality, target, *, unstratified=False):
    base = root / "significance" / "tuning" / modality / "unit"
    if target in BINARY:
        base /= UNSTRATIFIED_U_VERSION if unstratified else POOLED_CCU_VERSION
    return base / target


def tuning_calls(frame, target, *, unstratified_alpha=UNSTRATIFIED_ALPHA):
    """Return valid calls as booleans and preserve missing tests for denominators."""
    p = frame[f"p_{target}"]
    valid, called = p.notna(), p.lt(ALPHA)
    if target in BINARY:
        p_u = frame[f"p_u_{target}"]
        valid &= p_u.notna()
        called &= p_u.lt(unstratified_alpha)
    return called.where(valid, np.nan)


def load_conditional_tuning(modality, targets=TARGETS, sessions=None, *, include_effects=False):
    """Return p-values and metadata in feature-file order within each session."""
    catalog = NullCatalog("meso" if modality == "meso" else "bwm")
    groups = session_files(modality, report=True)
    eligible = groups.keys() & catalog.donors.keys()
    selected = eligible if sessions is None else set(sessions)
    if selected - eligible:
        raise ValueError(f"{modality}: requested sessions lack aligned tuning data.")
    frames = []
    for sid in sorted(selected):
        record = catalog.donors[sid]
        source_hash = record["fingerprint"][:12]
        with np.load(catalog.base / "sessions" / f"{sid}.npz") as trials:
            n_trials = len(trials["acquisition"])
        offset = 0
        for feature in groups[sid]:
            with np.load(feature) as z:
                frame = pd.DataFrame(z["xyz"], columns=["x", "y", "z"]).assign(atlas_id=z["atlas_id"])
            indices = np.arange(len(frame))
            name = f"{feature.stem}_{N_DRAWS}_{source_hash}_{catalog.fingerprint[:12]}.pqt"
            for target in targets:
                path = unit_tuning_dir(ROOT, modality, target) / name
                effect = "signed_effect" if target in BINARY else "statistic"
                columns = ["unit", "p", "status", "draws"]
                if include_effects:
                    columns.append(effect)
                tests = pd.read_parquet(path, columns=columns)
                tests = tests.sort_values("unit")
                np.testing.assert_array_equal(tests.unit, indices, err_msg=f"{feature.stem}: {target} unit order")
                valid = tests.status.eq("ok")
                if not (tests.draws[valid].eq(N_DRAWS).all() and tests.p.notna().eq(valid).all()):
                    raise ValueError(f"{feature.stem}: incomplete {target} tuning tests.")
                frame[f"p_{target}"] = tests.p.to_numpy()
                if include_effects:
                    frame[f"effect_{target}"] = tests[effect].to_numpy()
                if target in BINARY:
                    path_u = unit_tuning_dir(ROOT, modality, target, unstratified=True) / name
                    u = pd.read_parquet(path_u, columns=["unit", "p", "draws"]).sort_values("unit")
                    np.testing.assert_array_equal(u.unit, indices, err_msg=f"{feature.stem}: {target} U unit order")
                    if not u.draws[u.p.notna()].eq(N_DRAWS).all():
                        raise ValueError(f"{feature.stem}: incomplete {target} unstratified tests.")
                    frame[f"p_u_{target}"] = u.p.to_numpy()
            frames.append(frame.assign(session=sid, pid=feature.stem, unit=indices + offset, n_trials=n_trials))
            offset += len(frame)
    return pd.concat(frames, ignore_index=True)
