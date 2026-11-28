"""Load unit-level p-values from the report's conditional null catalog."""
import numpy as np
import pandas as pd

from decode_v2 import TARGETS
from null_targets import N_DRAWS, ROOT, NullCatalog
from sessions import session_files


def load_conditional_tuning(modality, targets=TARGETS, sessions=None):
    """Return p-values and metadata in feature-file order within each session."""
    catalog = NullCatalog("meso" if modality == "meso" else "bwm")
    groups = session_files(modality, report=True)
    eligible = groups.keys() & catalog.donors.keys()
    selected = eligible if sessions is None else set(sessions)
    if selected - eligible:
        raise ValueError(f"{modality}: requested sessions lack aligned tuning data.")
    base = ROOT / "significance" / "tuning" / modality / "unit"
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
                tests = pd.read_parquet(base / target / name, columns=["unit", "p", "status", "draws"])
                tests = tests.sort_values("unit")
                np.testing.assert_array_equal(tests.unit, indices, err_msg=f"{feature.stem}: {target} unit order")
                valid = tests.status.eq("ok")
                if not (tests.draws[valid].eq(N_DRAWS).all() and tests.p.notna().eq(valid).all()):
                    raise ValueError(f"{feature.stem}: incomplete {target} tuning tests.")
                frame[f"p_{target}"] = tests.p.to_numpy()
            frames.append(frame.assign(session=sid, pid=feature.stem, unit=indices + offset, n_trials=n_trials))
            offset += len(frame)
    return pd.concat(frames, ignore_index=True)
