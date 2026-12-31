"""Mangrove or not in every season of a pixel, from its probability in each, and the change between seasons
(docs/evolution.md, steps 2 and 3).

The evidence of a season is the log-odds of the probability against the season's threshold,
    L = logit(p) - logit(threshold - 0.5),
positive where the map says mangrove (p >= threshold) and the larger the clearer. The probabilities are stored in
whole percent, so many pixels sit exactly on a threshold: half a percent below it, none does, and every rule below
agrees with the map on which side of the threshold each pixel is. Three ways to turn the evidence of
the seasons, in time order, into a state per season (bool, seasons x pixels):

  threshold(L)       each season on its own, L > 0: the maps as they are, the raw change of step 2
  margin(L, delta)   the state of the first season is its own; a later season changes it only when the evidence is
                     clear on both sides of the change, |L| >= delta in the season before (on the side of the state)
                     and in the season after (on the other side); an unclear season keeps the state it had
  viterbi(L, eps)    the most likely sequence of states of a hidden Markov model with two states, mangrove and not,
                     that stays in its state from one season to the next with probability 1 - eps and changes with
                     probability eps; each season's evidence is its likelihood ratio, exp(L) (the threshold is where
                     both states explain the probability equally well). A change is kept only when the evidence of
                     the seasons after it outweighs log((1 - eps) / eps), so a single unclear season, or one that
                     flips and flips back, does not make one

margin(L, 0) and viterbi(L, 0.5) are threshold(L).

Unseen seasons. A pixel hidden by leftover haze or cloud in a season's composite (mangrove.evolution.hazy) says little
about the ground. evidence(..., unseen=...) gives it no evidence there, L = 0: both states explain it equally well,
so viterbi takes the state of that season from the other seasons. Only viterbi is meant for it; threshold and margin
would read L = 0 as no mangrove or as unclear.
"""
import numpy as np

CLIP = 0.25  # percent: 0 and 100 are clipped to keep logit finite, off the half-percent steps the thresholds sit on


def logit(percent):
    p = np.clip(np.asarray(percent, "float32"), CLIP, 100 - CLIP)
    return np.log(p / (100 - p))


def evidence(prob, thresholds, unseen=None):
    """L of each season, seasons x pixels (float32), from probabilities and thresholds in percent, in time order;
    0 where unseen (bool, seasons x pixels) is True."""
    L = np.stack([logit(p) - logit(t - 0.5) for p, t in zip(prob, thresholds)])
    if unseen is not None:
        L[np.asarray(unseen)] = 0
    return L


def threshold(L):
    return L > 0


def margin(L, delta):
    state = np.empty(L.shape, bool)
    state[0] = L[0] > 0
    for k in range(1, len(L)):
        side = np.where(state[k - 1], 1, -1)
        state[k] = np.where((side * L[k - 1] >= delta) & (-side * L[k] >= delta), ~state[k - 1], state[k - 1])
    return state


def viterbi(L, eps):
    stay, move = np.log1p(-eps), np.log(eps)
    v_m, v_n = L[0].astype("float64"), np.zeros(L.shape[1:])  # best log-likelihood of ending in mangrove, not
    back_m, back_n = [], []  # whether the best path into each state came from mangrove
    for k in range(1, len(L)):
        m_from_m, m_from_n = v_m + stay, v_n + move
        n_from_m, n_from_n = v_m + move, v_n + stay
        back_m.append(m_from_m >= m_from_n)
        back_n.append(n_from_m > n_from_n)
        v_m, v_n = np.maximum(m_from_m, m_from_n) + L[k], np.maximum(n_from_m, n_from_n)
    state = np.empty(L.shape, bool)
    state[-1] = v_m > v_n
    for k in range(len(L) - 1, 0, -1):
        state[k - 1] = np.where(state[k], back_m[k - 1], back_n[k - 1])
    return state


COUNTS = ("stable", "gain", "loss", "gain_in_gmw", "loss_in_gmw", "gmw_stable", "gmw_gain", "gmw_loss",
          "change_on_gmw_stable")


def counts(a, b, ga, gb, comparable):
    """Pixels, among comparable, of each of COUNTS between two seasons mapped a and b (bool) and GMW of the matching
    years ga and gb (bool): our stable mangrove, gain and loss, the part of our gain and loss that GMW also sees,
    GMW's stable mangrove, gain and loss, and our change where GMW sees none."""
    a, b, ga, gb = a & comparable, b & comparable, ga & comparable, gb & comparable
    gain, loss, gmw_gain, gmw_loss = ~a & b & comparable, a & ~b, ~ga & gb & comparable, ga & ~gb
    return np.array([(a & b).sum(), gain.sum(), loss.sum(), (gain & gmw_gain).sum(), (loss & gmw_loss).sum(),
                     (ga & gb).sum(), gmw_gain.sum(), gmw_loss.sum(), ((gain | loss) & (ga == gb)).sum()])


def change_f1(c):
    """Agreement of our change with GMW's, from counts(): F1 of the changed pixels, a gain matching only a gain and a
    loss only a loss. NaN when neither changes."""
    found, ours, theirs = c[3] + c[4], c[1] + c[2], c[6] + c[7]
    return 2 * found / (ours + theirs) if ours + theirs else float("nan")
