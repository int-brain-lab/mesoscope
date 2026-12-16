"""Check null exchangeability constraints and single-neuron statistics."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import combine_pvalues, mannwhitneyu

from common import _strata
from conditional_tuning import tuning_calls
from decode_top10 import WheelRanking, select_for_target
from decode_v2 import WHEEL, ridge
from decoder_map_significance import map_significance
from gpu_decode import decode_binary, decode_binary_targets
from null_significance import (LABEL, MannWhitney, WheelCorrelation, null_summary, pooled_masks,
                               publish_result, unstratified_u)
from null_targets import RECORD_FIELDS, NullCatalog, build_pool, fingerprint, groups, write_npz


def trial_data(offset=0):
    # Three acquisition blocks, including a return to the original block probability.
    seq = np.arange(99)
    block = seq // 33
    pattern = seq % 33
    side = pattern % 2
    contrast = (pattern % 7 != 0) * np.where(pattern % 5 == 0, 0.25, 1.0)
    return dict(segment=block, block=np.where(block == 1, 0.2, 0.8),
                acquisition=seq + seq // 7, feature_index=seq,
                stim_left=side, c_L=contrast * side, c_R=contrast * (1 - side),
                choice=2 * (pattern // 2 % 2) - 1, reward=pattern // 3 % 2,
                wheel_y=offset + np.arange(len(seq) * 6).reshape(-1, 6) / 7)


class NullTargetTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.labels = trial_data()
        for i, sid in enumerate(("a", "b", "c")):
            lab = trial_data(i * 1000)
            write_npz(self.root / "meso" / "sessions" / f"{sid}.npz",
                      **lab, fingerprint=fingerprint(lab, RECORD_FIELDS))
        build_pool(self.root, "meso", ("a", "b", "c"))
        self.source = NullCatalog("meso", self.root).session("a")
        self.addCleanup(self.source.catalog.pool._mmap.close)

    def test_binary_constraints(self):
        labels = self.labels
        contrast = labels["c_L"] + labels["c_R"]
        stim = self.source.read("stim", [22, 1, 17])
        pair = self.source.read("choice", [22, 1, 17])
        self.assertEqual(set(stim), {"stim_left", "c_L", "c_R"})
        self.assertEqual(set(pair), {"choice", "reward"})
        assert_array_equal(stim["c_L"] + stim["c_R"], np.tile(contrast, (3, 1)))
        assert_array_equal(stim["c_L"] > 0, (stim["stim_left"] == 1) & (contrast > 0))
        for indices in groups(labels["segment"], labels["choice"], contrast == 0):
            assert_array_equal(stim["stim_left"][:, indices].sum(1), np.repeat(labels["stim_left"][indices].sum(), 3))
        empirical = np.stack([labels[key] for key in pair], axis=-1)
        shuffled = np.stack(list(pair.values()), axis=-1)
        for indices in groups(labels["segment"], labels["stim_left"], contrast == 0):
            for a, b in zip(indices[::2], indices[1::2]):
                original = empirical[[a, b]]
                for draw in shuffled[:, [a, b]]:
                    self.assertTrue(np.array_equal(draw, original) or np.array_equal(draw, original[::-1]))
            if len(indices) % 2:
                assert_array_equal(shuffled[:, indices[-1]], np.tile(empirical[indices[-1]], (3, 1)))
        assert_array_equal(stim["stim_left"][[2, 0]], self.source.read("stim", [17, 22])["stim_left"])
        assert_array_equal(pair["reward"], self.source.read("feedback", [22, 1, 17])["reward"])

    def test_retry_transient_result_lock(self):
        temporary = Mock()
        temporary.replace.side_effect = [PermissionError, None]
        destination = self.root / "result.npz"
        with patch("null_significance.sleep") as wait:
            publish_result(temporary, destination)
        self.assertEqual(temporary.replace.call_count, 2)
        wait.assert_called_once_with(0.25)

    def test_wheel_chunks(self):
        view = self.source.view(acquisition=self.labels["acquisition"][::2])
        ids = range(20)
        wheel = self.source.read("wheel", ids, view)["wheel_y"]
        assert_array_equal(wheel, self.source.read("wheel_trial", ids, view)["wheel_y"])
        provenance = list(self.source.wheel_provenance(ids, view))
        self.assertTrue(any(len(segments) > 1 for _, _, segments in provenance))
        for draw, _, segments in provenance:
            expected = []
            for donor, acquisition in segments:
                self.assertIn(donor, ("b", "c"))
                lab = trial_data({"b": 1000, "c": 2000}[donor])
                pos = np.searchsorted(lab["acquisition"], acquisition)
                assert_array_equal(np.diff(pos), np.ones(len(pos) - 1))
                expected.append(lab["wheel_y"][pos])
            assert_array_equal(wheel[draw], np.concatenate(expected))

    def test_rank_statistic_and_calibration(self):
        rng = np.random.default_rng(19)
        labels = self.labels
        rates = rng.normal(size=(len(labels["choice"]), 160)).round(1)
        for target, field in LABEL.items():
            stat = MannWhitney(rates, labels, target)
            draws = self.source.read(target, range(200))
            pseudo = labels | {k: y[0] for k, y in draws.items()}
            expected, pairs = 0, 0
            for a, b in _strata(pseudo, target):
                if a.any() and b.any():
                    n = a.sum() * b.sum()
                    u = mannwhitneyu(rates[a, 0], rates[b, 0]).statistic
                    expected += u
                    pairs += n
            assert_allclose(stat.pooled_u(draws[field][:1])[0, 0], expected)
            assert_allclose(stat.score(draws[field][:1])[0, 0], min(expected, pairs - expected) / pairs)
            p = null_summary(stat.score(labels[field])[0], stat.score(draws[field]), tail="lower")["p"]
            self.assertLess(np.mean(p < 0.05), 0.10)

    def test_pooled_direction_cancels_opposing_strata(self):
        first = np.tile([1, 1, 0, 0], 4)
        labels = dict(block=np.repeat([0.8, 0.2], 8), choice=np.tile(np.repeat([1, -1], 4), 2),
                      c_L=first, c_R=1 - first, reward=np.ones(len(first)))
        rates = np.column_stack([first, np.r_[first[:8], 1 - first[8:]], np.ones(len(first))])
        stat = MannWhitney(rates, labels, "stim")
        assert_array_equal(stat.score(first)[0], [0, 0.5, 0.5])
        assert_array_equal(stat.score(first), stat.score(1 - first))
        assert_array_equal(2 * stat.pooled_u(first) - stat.den, -(2 * stat.pooled_u(1 - first) - stat.den))
        draws = np.stack([first, np.roll(first, 1), 1 - first])
        p = null_summary(stat.score(first)[0], stat.score(draws), tail="lower")["p"]
        swapped = null_summary(stat.score(1 - first)[0], stat.score(1 - draws), tail="lower")["p"]
        assert_array_equal(p, swapped)

        unbalanced = first.copy()
        unbalanced[3] = 1
        unbalanced[4:8] = 1
        stat = MannWhitney(rates, labels | {"c_L": unbalanced, "c_R": 1 - unbalanced}, "stim")
        self.assertEqual(stat.den, 11)
        assert_allclose(stat.score(unbalanced)[0, 1], 2.5 / 11)

    def test_unstratified_u_with_conditional_draws(self):
        session = dict(self.labels)
        n = len(session["choice"])
        session["X_task"] = np.random.default_rng(5).integers(0, 7, size=(2, n, 3))
        for i, (target, field) in enumerate(LABEL.items()):
            a, b = pooled_masks(session, target)
            use = a | b
            masks = np.vstack([a[use], self.source.read(target, range(20))[field][:, use] == 1])
            scores = []
            pairs = a.sum() * b.sum()
            for mask in masks:
                x = session["X_task"][:, use, i]
                u = mannwhitneyu(x[:, mask], x[:, ~mask], axis=1).statistic
                scores.append(np.minimum(u, pairs - u) / pairs)
            got = unstratified_u(session, self.source, target, [0, 1], 20)
            assert_array_equal(got.statistic, scores[0])
            expected = (1 + (np.asarray(scores[1:]) <= scores[0]).sum(axis=0)) / 21
            assert_array_equal(got.p, expected)

    def test_tuning_calls_require_both_binary_thresholds(self):
        frame = pd.DataFrame({"p_stim": [0.02, 0.05, 0.02, np.nan, 0.02],
                              "p_u_stim": [0.0009, 0.0009, 0.001, 0.0009, np.nan],
                              "p_wheel": [0.02, 0.05, 0.02, np.nan, 0.02]})
        assert_allclose(tuning_calls(frame, "stim").astype(float), [1, 0, 0, np.nan, np.nan])
        assert_allclose(tuning_calls(frame, "wheel").astype(float), [1, 0, 1, np.nan, 1])

    def test_decoder_map_significance_combines_sessions_then_corrects_targets(self):
        bins = pd.DataFrame({
            "target": ["stim"] * 5 + ["choice"] * 2,
            "hex": [1, 1, 2, 2, 3, 1, 1],
            "p": [0.01, 0.01, 0.3, 0.6, 0.01, 0.1, 0.1],
        })
        result = map_significance(bins, "meso").set_index(["target", "hex"])
        expected = combine_pvalues([0.01, 0.01], method="fisher").pvalue
        assert_allclose(result.loc[("stim", 1), "combined_p"], expected)
        assert_allclose(result.loc[("stim", 1), "adjusted_p"], 2 * expected)
        self.assertTrue(result.loc[("stim", 1), "significant"])
        self.assertTrue(np.isnan(result.loc[("stim", 3), "adjusted_p"]))
        self.assertFalse(result.loc[("choice", 1), "significant"])
        probes = pd.DataFrame({"target": ["stim", "stim", "choice"], "pid": ["a", "b", "a"],
                               "p": [0.001, 0.5, 0.02]})
        result = map_significance(probes, "bwm").set_index(["target", "pid"])
        assert_allclose(result.loc[("stim", "a"), "adjusted_p"], 0.002)
        assert_allclose(result.loc[("choice", "a"), "adjusted_p"], 0.02)

    def test_wheel_statistic_and_ties(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(3, 60, 6)) + np.arange(6)
        y = rng.normal(size=(2, 60, 6)) + np.arange(6)
        for target in ("wheel", "wheel_trial"):
            xa, ya = x, y
            if target == "wheel_trial":
                xa, ya = (v - v.mean(axis=1, keepdims=True) for v in (x, y))
            expected = np.corrcoef(np.concatenate([ya, xa]).reshape(5, -1))[:2, 2:]
            assert_allclose(WheelCorrelation(x, target).score(y), expected)
        result = null_summary([0.5, 0.8], [[0.5, np.nan], [0.6, 0.7]], tail="upper")
        assert_allclose(result["p"], [1, np.nan])
        assert_array_equal(result["status"], ["ok", "unscorable_null"])

    def test_batched_wheel_decoder_matches_single_draw(self):
        rng = np.random.default_rng(5)
        X = rng.normal(size=(12, 6, 30))
        targets = rng.normal(size=(9, 12, 6)) + np.arange(6)
        pools = [np.arange(10), np.arange(30)]
        for mode in ("speed", "residual"):
            expected = np.stack([ridge.decode(X, pools, y, target=mode, **WHEEL) for y in targets])
            actual = ridge.decode_loto_targets(X, pools, targets, lags=WHEEL["lags"], target=mode, batch=4)
            assert_allclose(actual, expected, atol=1e-10)

    def test_batched_selected_wheel_decoder_matches_single_draw(self):
        rng = np.random.default_rng(27)
        X = rng.normal(size=(12, 6, 20))
        targets = rng.normal(size=(9, 12, 6)) + np.arange(6)
        pools = [{0: rng.choice(X.shape[-1], 10, replace=False)} for _ in targets]
        for mode in ("speed", "residual"):
            expected = np.stack([ridge.decode(X, list(p.values()), y, target=mode, **WHEEL)
                                 for p, y in zip(pools, targets)])
            actual = ridge.decode_loto_selected(X, pools, targets, 1, lags=WHEEL["lags"], target=mode)
            assert_allclose(actual, expected, atol=1e-10)

    def test_batched_wheel_ranking_matches_single_draw(self):
        rng = np.random.default_rng(21)
        X = rng.normal(size=(32, 25, 6)).astype(np.float16)
        speeds = rng.normal(size=(8, 25, 6)).astype(np.float32)
        pools = [np.arange(18), np.arange(16, 32)]
        for target in ("wheel", "wheel_trial"):
            rankings = WheelRanking(X, pools, residual=target == "wheel_trial").select(speeds)
            for speed, selected in zip(speeds, rankings):
                expected = select_for_target(dict(X_wheel=X, wheel_y=speed), target, pools)
                self.assertEqual(selected.keys(), expected.keys())
                for key in expected:
                    assert_array_equal(selected[key], expected[key])

    def test_batched_logistic_matches_single_draw(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(35, 44))
        labels = np.stack([rng.permutation(np.arange(len(X)) % 2) for _ in range(8)])
        pools = [{0: rng.choice(X.shape[1], 10, replace=False), 1: np.arange(44)} for _ in labels]
        expected = [decode_binary(X, list(p.values()), y, roc_auc=True) for p, y in zip(pools, labels)]
        actual = decode_binary_targets(X, pools, labels, n_locations=2)
        assert_allclose(actual, expected, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
