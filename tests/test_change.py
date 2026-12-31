"""Tests of mangrove.change, the per-season evidence and the filters of false change of stage 5.

Run from the repository root:
    python -m unittest discover tests
"""
import itertools
import unittest

import numpy as np

from mangrove.change import change_f1, counts, evidence, margin, threshold, viterbi


def brute_force(L, eps):
    """The most likely sequence of states of one pixel, by trying every one (the same model as viterbi)."""
    best = None
    for seq in itertools.product((False, True), repeat=len(L)):
        ll = sum(L[k] for k in range(len(L)) if seq[k])
        ll += sum(np.log(eps) if seq[k] != seq[k - 1] else np.log1p(-eps) for k in range(1, len(L)))
        if best is None or ll > best[0] + 1e-9:
            best = (ll, seq)
    return np.array(best[1])


class Evidence(unittest.TestCase):
    def test_sides_of_the_threshold_as_the_map(self):
        p = np.arange(0, 101, dtype="uint8")
        for t in (1, 25, 41, 77, 99):
            L = evidence([p], [t])[0]
            np.testing.assert_array_equal(threshold(L[None])[0], p >= t)
            self.assertFalse((L == 0).any(), "no whole-percent probability may sit on the threshold")

    def test_unseen_gives_no_evidence(self):
        L = evidence([np.array([0, 100])], [50], unseen=np.array([[True, False]]))
        self.assertEqual(L[0, 0], 0)
        self.assertGreater(L[0, 1], 0)


class Filters(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.L = rng.normal(0, 3, (3, 5000)).astype("float32")

    def test_no_filter_is_the_threshold(self):
        np.testing.assert_array_equal(margin(self.L, 0), threshold(self.L))
        np.testing.assert_array_equal(viterbi(self.L, 0.5), threshold(self.L))

    def test_viterbi_is_the_most_likely_sequence(self):
        for eps in (0.3, 0.1, 0.02):
            states = viterbi(self.L[:, :500], eps)
            for i in range(500):
                np.testing.assert_array_equal(states[:, i], brute_force(self.L[:, i], eps), err_msg=f"eps {eps}")

    def test_viterbi_removes_a_flip_that_flips_back(self):
        np.testing.assert_array_equal(viterbi(np.array([[3.0], [-1.0], [3.0]]), 0.1).ravel(), [True, True, True])

    def test_viterbi_keeps_a_lasting_change(self):
        np.testing.assert_array_equal(viterbi(np.array([[4.0], [-4.0], [-4.0]]), 0.1).ravel(), [True, False, False])

    def test_unseen_season_takes_its_state_from_the_others(self):
        L = evidence([np.array([10]), np.array([95]), np.array([95])], [77, 77, 77], np.array([[True], [False], [False]]))
        np.testing.assert_array_equal(viterbi(L, 0.2).ravel(), [True, True, True])

    def test_margin_needs_clear_evidence_on_both_sides(self):
        unclear_before = np.array([[0.3], [-2.0], [-2.0]])
        np.testing.assert_array_equal(margin(unclear_before, 1).ravel(), [True, True, True])
        clear = np.array([[2.0], [-2.0], [-2.0]])
        np.testing.assert_array_equal(margin(clear, 1).ravel(), [True, False, False])


class Counts(unittest.TestCase):
    def test_counts_and_f1(self):
        a = np.array([1, 1, 0, 0, 1, 0], bool)
        b = np.array([1, 0, 1, 0, 1, 1], bool)
        ga = np.array([1, 1, 0, 0, 0, 0], bool)
        gb = np.array([1, 0, 1, 0, 0, 0], bool)
        comparable = np.array([1, 1, 1, 1, 1, 0], bool)  # the last pixel is left out
        c = counts(a, b, ga, gb, comparable)
        # stable, gain, loss, gain in GMW, loss in GMW, GMW stable, GMW gain, GMW loss, change where GMW has none
        np.testing.assert_array_equal(c, [2, 1, 1, 1, 1, 1, 1, 1, 0])
        self.assertAlmostEqual(change_f1(c), 1.0)
        self.assertTrue(np.isnan(change_f1(np.zeros(9))))


if __name__ == "__main__":
    unittest.main()
