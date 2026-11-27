"""Check null exchangeability constraints and single-neuron statistics."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import mannwhitneyu

from common import _strata
from null_significance import LABEL, MannWhitney, WheelCorrelation, null_summary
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
                    expected += min(u, n - u)
                    pairs += n
            assert_allclose(stat.score(draws[field][:1])[0, 0], expected / pairs)
            p = null_summary(stat.score(labels[field])[0], stat.score(draws[field]), tail="lower")["p"]
            self.assertLess(np.mean(p < 0.05), 0.10)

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


if __name__ == "__main__":
    unittest.main()
