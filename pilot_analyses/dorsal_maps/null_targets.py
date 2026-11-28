"""Build and read reproducible, trial-aligned null targets for the dorsal report."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from tempfile import mkstemp
from typing import NamedTuple

import numpy as np
import pandas as pd

from common import FEATURE_ROOT, REPORT_OUT, VARIABLES, trial_labels, trial_mask
from decode_v2 import MIN_TRIALS, apply_coverage, excluded_sessions
from sessions import LABEL_KEYS, session_files


VERSION = "conditional_v1"
ROOT = REPORT_OUT / "null_targets" / VERSION
N_DRAWS = 3000
DECODER_SMOKE = 200
DECODER_DRAWS = 1000
MODALITIES = ("meso", "bwm")
RECORD_FIELDS = (*LABEL_KEYS, "acquisition", "feature_index", "segment", "wheel_y")


class WheelUnavailable(ValueError):
    """The same-modality donor pool cannot supply a requested chunk."""


def rng_for(modality, session, recipe, draw):
    key = f"{VERSION}|{modality}|{session}|{recipe}|{draw}".encode()
    seed = int.from_bytes(hashlib.blake2b(key, digest_size=16).digest(), "little")
    return np.random.Generator(np.random.PCG64(seed))


def fingerprint(arrays, keys):
    value = hashlib.sha256()
    for key in keys:
        x = np.ascontiguousarray(arrays[key])
        value.update(f"{key}:{x.dtype}:{x.shape}\n".encode())
        value.update(x.tobytes())
    return value.hexdigest()


def groups(*columns):
    members = {}
    for i, key in enumerate(zip(*columns)):
        members.setdefault(key, []).append(i)
    return [np.array(rows, dtype=np.int64) for rows in members.values()]


class BinaryRecipe:
    def __init__(self, modality, session, labels):
        self.modality, self.session, self.labels = modality, session, labels
        side, choice = labels["stim_left"], labels["choice"]
        self.contrast = labels["c_L"] + labels["c_R"]
        zero = self.contrast == 0
        self.stim_groups = [ix for ix in groups(labels["segment"], choice, zero) if np.ptp(side[ix])]
        pairs = [ix[:len(ix) // 2 * 2].reshape(-1, 2) for ix in groups(labels["segment"], side, zero)]
        self.pairs = np.concatenate(pairs, axis=0)

    def swapped_pairs(self, draw):
        rng = rng_for(self.modality, self.session, "choice_feedback", draw)
        return self.pairs[rng.integers(2, size=len(self.pairs)).astype(bool)]

    def stimulus_sources(self, draw):
        """Return the source trial index for each permuted stimulus-side label."""
        sources = np.arange(len(self.labels["stim_left"]))
        rng = rng_for(self.modality, self.session, "stim", draw)
        for group in self.stim_groups:
            sources[group] = rng.permutation(group)
        return sources

    def batch(self, draws):
        shape = (len(draws), len(self.labels["choice"]))
        side, choice, reward = (np.broadcast_to(self.labels[k], shape).astype(np.int8, copy=True)
                                for k in ("stim_left", "choice", "reward"))
        for i, draw in enumerate(draws):
            side[i] = self.labels["stim_left"][self.stimulus_sources(draw)]
            j, k = self.swapped_pairs(draw).T
            for target in (choice, reward):
                target[i, j], target[i, k] = target[i, k], target[i, j]
        return dict(stim_left=side, choice=choice, reward=reward)

    def audit(self):
        a, b = self.pairs.T
        return dict(stim_movable=sum(map(len, self.stim_groups)), pairs=len(a),
                    choice_movable=2 * np.count_nonzero(self.labels["choice"][a] != self.labels["choice"][b]),
                    feedback_movable=2 * np.count_nonzero(self.labels["reward"][a] != self.labels["reward"][b]),
                    contrast_mismatches=np.count_nonzero(self.contrast[a] != self.contrast[b]))


def write_npz(path, **data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **data)
    tmp.replace(path)


def aligned_trials(raw, cached, session):
    mask = trial_mask(raw)
    labels = trial_labels(raw, mask)
    for key in LABEL_KEYS:
        np.testing.assert_array_equal(labels[key], cached[key], err_msg=f"{session}: {key}")
    return raw, mask, labels


def source_trials(modality, session, collection, subjects, cached, bwm_path):
    from one.alf.exceptions import ALFObjectNotFound
    from one.api import ONE

    if bwm_path is not None:
        alf = bwm_path / collection
        tables = sorted(alf.glob("#*/_ibl_trials.table*.pqt"), reverse=True)
        tables.extend(alf.glob("_ibl_trials.table*.pqt"))
        for table in tables:
            try:
                return aligned_trials(pd.read_parquet(table), cached, session)
            except (AssertionError, KeyError):
                continue
    one = ONE(base_url="https://alyx.internationalbrainlab.org", silent=True, cache_rest=None)
    if subjects is not None and modality == "meso":
        from pca_timecourses import LocalMeso

        try:
            path = one.eid2path(session)
            if path is not None:
                local = LocalMeso(subjects.joinpath(*path.parts[-3:]))
                return aligned_trials(local.load_object(session, "trials", collection=collection), cached, session)
        except (ALFObjectNotFound, AssertionError, OSError, KeyError, ValueError):
            pass
    return aligned_trials(one.load_object(session, "trials", collection=collection), cached, session)


def build_record(job):
    root, modality, session, files, subjects, bwm_path = job
    path = root / modality / "sessions" / f"{session}.npz"
    with np.load(files[0]) as z:
        cached = {k: z[k] for k in (*LABEL_KEYS, "wheel_y")}
        collection = str(z["task_collection"]) if modality == "meso" else "alf"
    for file in files[1:]:
        with np.load(file) as z:
            for key in cached:
                np.testing.assert_array_equal(cached[key], z[key], err_msg=f"{file.stem}: {key}")
    report = apply_coverage(session, cached, modality)
    if len(report["choice"]) < MIN_TRIALS:
        return None
    if path.exists():
        with np.load(path) as z:
            for key in report:
                np.testing.assert_array_equal(z[key], report[key], err_msg=f"{session}: cached {key} changed")
        return session
    raw, mask, labels = source_trials(modality, session, collection, subjects, cached, bwm_path)
    block = np.asarray(raw["probabilityLeft"])
    runs = np.r_[0, np.cumsum(block[1:] != block[:-1])]
    labels.update(acquisition=np.flatnonzero(mask), feature_index=np.arange(mask.sum()),
                  segment=runs[mask], wheel_y=cached["wheel_y"])
    labels = apply_coverage(session, labels, modality)
    write_npz(path, **labels, fingerprint=fingerprint(labels, RECORD_FIELDS))
    print(modality, session, len(labels["choice"]), "aligned trials", flush=True)
    return session


def bwm_session_paths():
    from brainwidemap import bwm_query

    table = bwm_query().drop_duplicates("eid")
    return {r.eid: FEATURE_ROOT.parent / r.lab / "Subjects" / r.subject / str(r.date) / f"{r.session_number:03d}"
            for r in table.itertuples()}


def build_pool(root, modality, expected):
    base = root / modality
    wheel, donors, audit = [], [], []
    offset = 0
    for sid in expected:
        path = base / "sessions" / f"{sid}.npz"
        with np.load(path) as z:
            labels = dict(z)
        y = labels["wheel_y"]
        good = np.isfinite(y).all(axis=1)
        wheel.append(y[good])
        donors.append(dict(session=sid, start=offset, count=int(good.sum()), acquisition=labels["acquisition"][good].tolist(),
                           fingerprint=str(labels["fingerprint"])))
        offset += int(good.sum())
        audit.append(dict(session=sid, trials=len(y), **BinaryRecipe(modality, sid, labels).audit()))
    if len(donors) < 2 or offset == 0:
        raise ValueError(f"{modality}: at least two aligned sessions and a nonempty wheel pool are required.")
    manifest_bytes = json.dumps(dict(version=VERSION, draws=N_DRAWS, donors=donors)).encode()
    pool_id = hashlib.sha256(manifest_bytes).hexdigest()
    pool_path = base / f"wheel_{pool_id}.npy"
    if not pool_path.exists():
        tmp = pool_path.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            np.save(stream, np.concatenate(wheel))
        tmp.replace(pool_path)
    manifest = base / "manifest.json"
    temp = manifest.with_suffix(".tmp")
    temp.write_bytes(manifest_bytes)
    temp.replace(manifest)
    pd.DataFrame(audit).to_csv(base / "binary_audit.csv", index=False)
    catalog = NullCatalog(modality, root=root)
    wheel_audit = []
    for sid in catalog.donors:
        source = catalog.session(sid)
        views = [source.view()]
        if catalog.donors[sid]["count"]:
            views.append(source.view("wheel_finite"))
        else:
            wheel_audit.append(dict(session=sid, view="wheel_finite", trials=0, status="no_finite_wheel"))
        for view in views:
            try:
                starts = source.wheel_starts(view)
                first = np.searchsorted(source.ends, starts, side="right")
                last = np.searchsorted(source.ends, starts + len(view.positions) - 1, side="right")
                used = set()
                for a, b in zip(first, last):
                    used.update(range(a, b + 1))
                wheel_audit.append(dict(session=sid, view=view.name, trials=len(view.positions),
                                        donors_total=len(source.donors), donors_sampled=len(used),
                                        draws=N_DRAWS, seam_draws=np.count_nonzero(first != last), status="ok"))
            except WheelUnavailable:
                wheel_audit.append(dict(session=sid, view=view.name, trials=len(view.positions),
                                        status="no_donor_chunk"))
    pd.DataFrame(wheel_audit).to_csv(base / "wheel_audit.csv", index=False)


class TrialView(NamedTuple):
    name: str
    positions: np.ndarray


class NullCatalog:
    def __init__(self, modality, root=ROOT):
        self.modality = modality
        self.base = root / modality
        raw = (self.base / "manifest.json").read_bytes()
        manifest = json.loads(raw)
        self.fingerprint = hashlib.sha256(raw).hexdigest()
        self.donors = {d["session"]: d for d in manifest["donors"]}
        if manifest["version"] != VERSION or manifest["draws"] != N_DRAWS:
            raise ValueError("Incompatible null catalog manifest")
        self.pool = np.load(self.base / f"wheel_{self.fingerprint}.npy", mmap_mode="r")

    def session(self, session):
        return SessionNulls(self, session)


class SessionNulls:
    def __init__(self, catalog, session):
        self.catalog, self.session = catalog, session
        with np.load(catalog.base / "sessions" / f"{session}.npz") as source:
            self.labels = dict(source)
        self.fingerprint = fingerprint(self.labels, RECORD_FIELDS)
        if self.fingerprint != str(self.labels["fingerprint"]) or self.fingerprint != catalog.donors[session]["fingerprint"]:
            raise ValueError(f"{session}: catalog inputs changed since the donor pool was built")
        self.binary = BinaryRecipe(catalog.modality, session, self.labels)
        names = sorted(s for s, d in catalog.donors.items() if s != session and d["count"])
        order = rng_for(catalog.modality, session, "wheel_order", 0).permutation(names)
        self.donors = [catalog.donors[s] for s in order]
        self.ends = np.cumsum([d["count"] for d in self.donors], dtype=np.int64)

    def view(self, name="report", *, acquisition=None):
        count = len(self.labels["choice"])
        if acquisition is not None:
            ids = np.asarray(acquisition)
            positions = np.searchsorted(self.labels["acquisition"], ids)
            if (positions >= count).any() or not np.array_equal(self.labels["acquisition"][positions], ids):
                raise ValueError("Unknown acquisition trial in null view")
        elif name == "wheel_finite":
            positions = np.flatnonzero(np.isfinite(self.labels["wheel_y"]).all(axis=1))
        elif name == "report":
            positions = np.arange(count)
        else:
            raise ValueError(f"Unknown null trial view: {name}")
        if not len(positions) or np.any(np.diff(positions) <= 0):
            raise ValueError("Null view must contain unique trials in acquisition order.")
        return TrialView(name, positions)

    def validate(self, empirical, view):
        for key in (*LABEL_KEYS, "wheel_y"):
            np.testing.assert_array_equal(self.labels[key][view.positions], empirical[key],
                                          err_msg=f"{self.session}: {key} does not match catalog")

    def _view_binary(self, view):
        positions = view.positions
        labels = {k: self.labels[k][positions] for k in (*LABEL_KEYS, "segment")}
        return BinaryRecipe(self.catalog.modality, self.session, labels)

    def _artifact(self, kind, view, generate):
        view_id = hashlib.sha256(view.positions.astype("<i8").tobytes()).hexdigest()[:16]
        name = f"{self.session}_{self.fingerprint[:16]}_{view_id}_{kind}.npz"
        path = self.catalog.base / "draws" / name
        # Unique scratch names allow consumers to materialize the same deterministic artifact concurrently.
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, name = mkstemp(suffix=".npz", dir=path.parent)
            scratch = Path(name)
            try:
                with os.fdopen(fd, "wb") as stream:
                    np.savez_compressed(stream, **generate())
                try:
                    scratch.replace(path)
                except PermissionError:
                    if not path.exists():
                        raise
            finally:
                scratch.unlink(missing_ok=True)
        with np.load(path) as z:
            return dict(z)

    def read(self, target, draws, view=None):
        view = self.view() if view is None else view
        ids = np.asarray(list(draws), dtype=int)
        if np.any((ids < 0) | (ids >= N_DRAWS)):
            raise ValueError(f"Draw IDs must be in [0, {N_DRAWS}).")
        if target in VARIABLES:
            binary = self.binary_draws(view, ids)
            if target == "stim":
                side = binary["stim_left"]
                magnitude = self.binary.contrast[view.positions]
                return dict(stim_left=side, c_L=np.where(side, magnitude, 0),
                            c_R=np.where(side, 0, magnitude))
            return {key: binary[key] for key in ("choice", "reward")}
        if target not in ("wheel", "wheel_trial"):
            raise ValueError(f"Unknown target: {target}")
        starts = self.wheel_starts(view)[ids]
        index = starts[:, None] + np.arange(len(view.positions))
        donor = np.searchsorted(self.ends, index, side="right")
        starts_in_pool = np.array([d["start"] for d in self.donors])
        begin = np.r_[0, self.ends[:-1]]
        return {"wheel_y": self.catalog.pool[starts_in_pool[donor] + index - begin[donor]]}

    def binary_draws(self, view, ids):
        key = tuple(view.positions)
        if getattr(self, "_binary_view", None) != key:
            self._binary_cache = self._artifact(
                "binary", view, lambda: self._view_binary(view).batch(range(N_DRAWS)))
            self._binary_view = key
        return {k: x[ids] for k, x in self._binary_cache.items()}

    def wheel_starts(self, view):
        length = len(view.positions)
        if not len(self.ends) or self.ends[-1] < length:
            raise WheelUnavailable(f"{self.session}: no wheel donor chunk of length {length}")
        key = tuple(view.positions)
        if getattr(self, "_wheel_view", None) != key:
            # Pool metadata in the cache key guards against reuse after cohort changes.
            kind = "wheel_" + self.catalog.fingerprint[:16]
            self._wheel_cache = self._artifact(
                kind, view, lambda: {"start": np.array([
                    rng_for(self.catalog.modality, self.session, "wheel_start", d).integers(self.ends[-1] - length + 1)
                    for d in range(N_DRAWS)])})["start"]
            self._wheel_view = key
        return self._wheel_cache

    def wheel_provenance(self, draws, view=None):
        view = self.view() if view is None else view
        starts = self.wheel_starts(view)
        begin = np.r_[0, self.ends[:-1]]
        for draw in draws:
            a, b = starts[draw], starts[draw] + len(view.positions)
            segments = [(d["session"], d["acquisition"][max(a, begin[i]) - begin[i]:min(b, self.ends[i]) - begin[i]])
                        for i, d in enumerate(self.donors) if a < self.ends[i] and b > begin[i]]
            yield draw, int(a), segments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modality", choices=MODALITIES)
    parser.add_argument("--subjects", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--session", action="append", help="Restrict to listed sessions in a separate pilot catalog.")
    args = parser.parse_args()
    files = session_files(args.modality, report=True)
    excluded = excluded_sessions() if args.modality == "meso" else set()
    selected = sorted(set(files) - excluded)
    if args.session:
        if args.root == ROOT:
            parser.error("Use a separate --root for a restricted catalog")
        if set(args.session) - set(selected):
            parser.error("Requested sessions must belong to the report cohort")
        selected = sorted(set(args.session))
    cache_paths = bwm_session_paths() if args.modality == "bwm" else {}
    jobs = [(args.root, args.modality, sid, files[sid], args.subjects, cache_paths.get(sid)) for sid in selected]
    if args.jobs == 1:
        verified = list(map(build_record, jobs))
    else:
        with ProcessPoolExecutor(args.jobs) as pool:
            verified = list(pool.map(build_record, jobs))
    build_pool(args.root, args.modality, [sid for sid in verified if sid is not None])


if __name__ == "__main__":
    main()
