"""Checks for temporal support, fold isolation, and the paired ridge decoder."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge

from common import bin_neurons
from decode_v2 import REPORT_HEX_SIZE
from pca_pilot import fit_basis, fold_scores, outer_folds, overlaps, ridge_predictions
from pca_meso_maps import retained_folds, spatial_pc_features
from pca_timecourses import covered_trial_ids, epoch_intervals, trial_geometry
from pca_whole_meso import all_predictions, full_session_basis, lagged_components


class TestPcaPilot(unittest.TestCase):
    def test_shared_support_is_excluded(self):
        np.testing.assert_array_equal(
            overlaps(np.array([[0, 1], [1, 2], [3, 4], [5, 6]]), np.array([[1, 1.8], [4, 4.6]])),
            [True, True, True, False])

    def test_epoch_bins_and_equal_trial_weights(self):
        trials = {"stimOn_times": np.array([0., 2.]), "feedback_times": np.array([0.11, 2.32])}
        intervals, owner = epoch_intervals(trials, np.ones(2, bool))
        np.testing.assert_array_equal(owner, [0, 0, 1, 1, 1])
        np.testing.assert_allclose(intervals[-1], [2.4, 2.6])
        rng = np.random.default_rng(10)
        bins = rng.normal(size=(5, 12))
        decoder_inputs = rng.normal(size=(2, 12))
        indices, mean, *_ = fit_basis(bins, owner, intervals, intervals[[0, 2], None],
                                      decoder_inputs, np.array([0, 1]), np.empty(0, int))
        expected = (bins[:2].mean(axis=0) + bins[2:].mean(axis=0)) / 2
        np.testing.assert_allclose(mean, expected[indices])

    def test_feedback_clock_artifacts_are_rejected(self):
        trials = dict(intervals=np.array([[0, 3], [4, 7], [8, 11]]),
                      stimOn_times=np.array([1, 5, 9]), firstMovement_times=np.array([2, 6, 10]),
                      feedback_times=np.array([2.5, 1000, 9.5]))
        np.testing.assert_array_equal(trial_geometry(trials), [True, False, False])

    def test_partial_mesoscope_trial_coverage(self):
        with TemporaryDirectory() as folder, patch("decode_v2.FEATURE_ROOT", Path(folder)):
            masks = Path(folder) / "meso_trial_coverage"
            masks.mkdir()
            np.save(masks / "session.npy", [True, False, True, True])
            np.testing.assert_array_equal(
                covered_trial_ids("session", "meso", np.array([1, -1, 1, -1])), [0, 2, 3])

    def test_ridge_predictions_match_reference(self):
        rng = np.random.default_rng(0)
        penalties = np.array([0.1, 1.0, 10.0])
        for n, m in [(27, 16), (16, 27)]:
            X, y, T = rng.normal(size=(n, m)), rng.normal(size=n), rng.normal(size=(9, m))
            result = ridge_predictions(X, y, T, penalties)
            reference = [Ridge(alpha=a).fit(X, y).predict(T) for a in penalties]
            np.testing.assert_allclose(result, reference, atol=1e-10)

    def test_whole_session_linear_kernel_matches_wide_readout(self):
        rng = np.random.default_rng(5)
        X = rng.normal(size=(36, 90))
        train, test = np.arange(24), np.arange(24, 36)
        K = X @ X.T
        penalties = np.array([0.1, 1.0])
        y = rng.normal(size=len(train))
        np.testing.assert_allclose(
            all_predictions(K, train, test, y, penalties, False),
            [Ridge(alpha=a).fit(X[train], y).predict(X[test]) for a in penalties], atol=1e-8)
        y = (y > 0).astype(int)
        np.testing.assert_allclose(
            all_predictions(K, train, test, y, penalties, True),
            [LogisticRegression(C=c, class_weight="balanced", tol=1e-7).fit(X[train], y)
             .decision_function(X[test]) for c in penalties], atol=1e-4)

    def test_whole_session_basis_and_wheel_lag_prefix(self):
        rng = np.random.default_rng(12)
        epochs = rng.normal(size=(24, 13)).astype(np.float32)
        task = rng.normal(size=(13, 12, 3)).astype(np.float32)
        wheel = rng.normal(size=(13, 12, 6)).astype(np.float32)
        task[0, 0, 0] = np.nan
        units, _, _, basis, explained = full_session_basis(epochs, np.repeat(range(12), 2), task, wheel)
        np.testing.assert_array_equal(units, np.arange(1, 13))
        np.testing.assert_allclose(basis.T @ basis, np.eye(12), atol=1e-6)
        np.testing.assert_allclose(explained[-1], 1, atol=1e-6)
        features = wheel[units].transpose(1, 2, 0)
        np.testing.assert_allclose(lagged_components(features, basis)[:, :15],
                                   lagged_components(features, basis[:, :5]), atol=1e-6)

    def test_spatial_pca_uses_only_local_units_and_preserves_outer_folds(self):
        rng = np.random.default_rng(15)
        n, p = 60, 55
        xyz = np.repeat([[0, 0, 0], [1.5, 0, 0]], p, axis=0)
        s = dict(xyz=xyz, X_task=rng.normal(size=(2*p, n, 3)).astype(np.float32),
                 X_wheel=rng.normal(size=(2*p, n, 6)).astype(np.float32))
        epochs = rng.normal(size=(2*n, 2*p)).astype(np.float32)
        owner = np.repeat(np.arange(n), 2)
        trial_ids = np.arange(n)
        local = spatial_pc_features(s, epochs, owner, trial_ids, [0], "hex")
        epochs[:, p:] *= 200
        altered = spatial_pc_features(s, epochs, owner, trial_ids, [0], "hex")
        np.testing.assert_array_equal(local[0][0], altered[0][0])
        self.assertEqual(local[0][1].shape, (n, 6, 50))
        y = np.tile([0, 1], n // 2)
        keep = trial_ids[trial_ids != 5]
        folds = retained_folds(y, trial_ids, keep, True)
        for (_, actual), (_, report) in zip(folds, outer_folds(y, True)):
            np.testing.assert_array_equal(keep[actual], report[report != 5])

    def test_shared_component_contributions_add_to_whole_session_projection(self):
        rng = np.random.default_rng(24)
        n, p = 24, 55
        xyz = np.repeat([[0, 0, 0], [1.5, 0, 0]], p, axis=0)
        task = rng.normal(size=(2*p, n, 3)).astype(np.float32)
        wheel = rng.normal(size=(2*p, n, 6)).astype(np.float32)
        epochs = rng.normal(size=(3*n, 2*p)).astype(np.float32)
        owners = np.repeat(np.arange(n), 3)
        locations = np.unique(bin_neurons(xyz, size=REPORT_HEX_SIZE))
        parts = spatial_pc_features(dict(xyz=xyz, X_task=task, X_wheel=wheel),
                                    epochs, owners, np.arange(n), locations, "session")
        ids, mean, scale, basis, _ = full_session_basis(epochs, owners, task, wheel, max_components=50)
        for i, array in enumerate((task, wheel)):
            expected = ((array[ids].transpose(1, 2, 0) - mean) / scale) @ basis
            np.testing.assert_allclose(sum(part[i] for part in parts.values()), expected, atol=3e-6)

    def test_held_out_samples_leave_basis_and_selection_unchanged(self):
        rng = np.random.default_rng(8)
        n = 60
        owner = np.repeat(np.arange(n), 2)
        start = 5 * owner + np.tile([0, 0.2], n)
        bounds = np.c_[start, start + 0.2]
        readout = np.c_[5 * np.arange(n), 5 * np.arange(n) + 0.5][:, None, :]
        epoch = rng.normal(size=(n * 2, 13))
        trace = epoch.reshape(n, 2, 13)
        features = trace.mean(axis=1)
        target = (features[:, 0] > np.median(features[:, 0])).astype(int)
        train, test = outer_folds(target, True)[0]
        control = epoch.copy()
        control[np.isin(owner, test)] += 1000
        held_out = features.copy()
        held_out[test] -= 1000

        fit = fit_basis(epoch, owner, bounds, readout, features, train, test)
        second_fit = fit_basis(control, owner, bounds, readout, held_out, train, test)
        for a, b in zip(fit, second_fit):
            np.testing.assert_array_equal(a, b)
        indices, mean, scale, basis, _ = fit
        np.testing.assert_allclose(
            (((trace[:, :, indices] - mean) / scale) @ basis).mean(axis=1),
            ((features[:, indices] - mean) / scale) @ basis)

        data = dict(activity=epoch, owner=owner, epoch_support=bounds, analysis_support=readout)
        scores, settings = fold_scores(data, features, target, "stim")
        _, changed = fold_scores(dict(data, activity=control), held_out, target, "stim")
        self.assertEqual(settings[0], changed[0])
        self.assertEqual(sum(f["test_trials"] for f in settings), n)
        self.assertTrue(np.isfinite(list(scores.values())).all())

        wheel = trace[:, :, 0] + rng.normal(size=(n, 2)) * 0.1
        for name in ("wheel", "wheel_trial"):
            scores, folds = fold_scores(data, trace, wheel, name)
            self.assertEqual(sum(f["test_trials"] for f in folds), n)
            self.assertTrue(np.isfinite(list(scores.values())).all())


if __name__ == "__main__":
    unittest.main()
