"""Tests of mangrove.health on made-up canopies. Run from the repository root: python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mangrove.health import ANOMALY_INDICES, HEALTH_INDICES, LIMIT, fit_classes, fit_reference, index_values, undark  # noqa: E402

# Reflectance of blue, green, red, nir, swir16, swir22 in three canopies, from the least green and moist up
CANOPIES = np.array([[.05, .08, .09, .16, .17, .12], [.03, .06, .05, .22, .12, .06], [.02, .04, .025, .30, .10, .04]])


def pixels(n, rng, canopies=CANOPIES):
    kind = rng.integers(0, len(canopies), n)
    return (canopies[kind] * rng.normal(1, .04, (n, 6))).T, kind


class Health(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)
        x, self.kind = pixels(6000, self.rng)
        self.light = np.array([[1.3, 1.1, 1.1, .8, 1.1, 1], [1] * 6, [1, 1, .9, 1.1, .95, 1]])[:, :, None]
        self.x = x * self.light * self.rng.normal(1, .01, (3, *x.shape))  # the same canopy under three lights
        other = np.array([[.03, .05, .04, .30, .18, .09]]) * self.rng.normal(1, .05, (4000, 6))
        self.other = other.T * self.light  # vegetation outside the mangrove, under the same lights
        self.ref = fit_reference(self.x, self.other)

    def anomaly(self, x, t):
        return self.ref.anomaly(self.ref.indices(x, t))

    def test_difference_between_images_is_removed(self):
        for t in (0, 2):
            for kind in range(3):
                mine = self.kind == kind
                self.assertLess(abs(self.anomaly(self.x[t], t) - self.anomaly(self.x[1], 1))[mine].mean(), .1)

    def test_damage_to_a_minority_survives(self):
        hurt = np.zeros(self.kind.size, bool)
        hurt[:1500] = True
        x = self.x.copy()
        x[2][:, hurt] *= np.array([1.2, 1, 1.5, .75, 1.4, 1.6])[:, None]
        ref = fit_reference(x, self.other)
        d = ref.change(ref.anomaly(ref.indices(x[1], 1)), ref.anomaly(ref.indices(x[2], 2)), 2)
        self.assertGreater((d[hurt] <= -2).mean(), .9)
        self.assertLess((d[~hurt] <= -2).mean(), .1)

    def test_change_of_the_whole_mangrove_survives(self):
        x = self.x.copy()
        x[0] *= np.array([1.3, 1.1, 1.5, .7, 1.2, 1.5])[:, None]  # all of it lost leaves before the first season
        ref = fit_reference(x, self.other)
        before, after = ref.anomaly(ref.indices(x[0], 0)), ref.anomaly(ref.indices(x[1], 1))
        self.assertGreater((ref.change(before, after, 1) > 0).mean(), .95)
        quiet = self.anomaly(self.x[1], 1) - self.anomaly(self.x[0], 0)
        self.assertLess(abs(np.median(quiet)), .2 * np.median(after - before))

    def test_anomaly_sign_and_limit(self):
        a = self.anomaly(self.x[1], 1)
        self.assertLess(a[self.kind == 0].mean(), a[self.kind == 2].mean())
        worse = self.ref.indices(self.x[1], 1)
        worse[[HEALTH_INDICES.index(n) for n in ANOMALY_INDICES]] -= 100
        np.testing.assert_allclose(self.ref.anomaly(worse), -LIMIT)

    def test_classes_are_found_and_ordered(self):
        model = fit_classes(self.ref.indices(self.x[1], 1), 3, seed=0)
        for t in range(3):
            found, p = model.predict(self.ref.indices(self.x[t], t))
            self.assertGreater((found == self.kind + 1).mean(), .95)
            self.assertTrue(((p > 0) & (p <= 1)).all())

    def test_undefined_index_is_nan(self):
        self.assertTrue(np.isnan(index_values(np.zeros((6, 1)))).any())


class Dark(unittest.TestCase):
    def test_only_dark_pixels_of_the_dense_classes_move(self):
        classes, nir = np.array([1, 2, 3, 4, 4, 5, 5]), np.array([.05, .05, .05, .15, .17, .15, .17])
        self.assertEqual(undark(classes, nir).tolist(), [1, 2, 3, 3, 4, 3, 5])


if __name__ == "__main__":
    unittest.main()
