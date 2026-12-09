import numpy as np
import pytest

from pairtaste import bt


def test_loss_with_no_opinion_is_log_two_per_pick():
    diffs = np.random.default_rng(0).normal(size=(7, 4))
    assert bt.loss(np.zeros(4), diffs, l2=1.0) == pytest.approx(7 * np.log(2))


def test_gradient_matches_finite_differences():
    rng = np.random.default_rng(1)
    diffs, w, w0 = rng.normal(size=(30, 5)), rng.normal(size=5), rng.normal(size=5)
    weights = rng.uniform(0.5, 2.0, size=30)
    g = bt.grad(w, diffs, weights, l2=0.7, w0=w0)
    eps = 1e-6
    for i in range(5):
        e = np.zeros(5)
        e[i] = eps
        num = (bt.loss(w + e, diffs, weights, 0.7, w0) - bt.loss(w - e, diffs, weights, 0.7, w0)) / (2 * eps)
        assert g[i] == pytest.approx(num, rel=1e-5, abs=1e-7)


def test_gradient_sign_pushes_the_winner_up():
    # one pick: image a (features [1, 0]) beat image b (features [0, 1])
    feats = np.array([[1.0, 0.0], [0.0, 1.0]])
    diffs = bt.pair_diffs(feats, np.array([[0, 1]]))
    w = np.zeros(2)
    g = bt.grad(w, diffs, l2=1e-9)
    assert g @ diffs[0] < 0, "the loss falls as the winner's margin grows"
    assert g[0] < 0 < g[1], "descent raises the winner's weight and lowers the loser's"
    stepped = w - 0.5 * g
    assert bt.sigmoid(diffs @ stepped)[0] > bt.sigmoid(diffs @ w)[0] == 0.5


def test_fit_with_no_picks_returns_the_start():
    w0 = np.array([0.3, -0.2, 0.1])
    assert np.array_equal(bt.fit(np.zeros((0, 3)), w0=w0), w0)
    assert np.array_equal(bt.fit(np.zeros((0, 3)), dim=3), np.zeros(3))


def test_fit_reaches_the_minimum():
    rng = np.random.default_rng(2)
    diffs = rng.normal(size=(200, 6))
    w = bt.fit(diffs, l2=0.5)
    assert np.max(np.abs(bt.grad(w, diffs, l2=0.5))) < 1e-6


def test_fit_recovers_a_known_taste_direction():
    rng = np.random.default_rng(3)
    dim, n_images = 16, 400
    feats = rng.normal(size=(n_images, dim))
    true_w = rng.normal(size=dim)
    true_w *= 2.0 / np.linalg.norm(true_w)

    def sample(n):
        a, b = rng.integers(0, n_images, size=(2, n))
        a, b = a[a != b], b[a != b]
        a_wins = rng.random(len(a)) < bt.sigmoid((feats[a] - feats[b]) @ true_w)
        return np.stack([np.where(a_wins, a, b), np.where(a_wins, b, a)], axis=1)

    train, test = sample(3000), sample(2000)
    w = bt.fit(bt.pair_diffs(feats, train), l2=1.0)
    cosine = w @ true_w / (np.linalg.norm(w) * np.linalg.norm(true_w))
    assert cosine > 0.95
    learned = bt.pairwise_accuracy(feats @ w, test)
    oracle = bt.pairwise_accuracy(feats @ true_w, test)
    assert learned > oracle - 0.02
    assert bt.pairwise_accuracy(feats @ -w, test) < 0.5, "flipping the model flips the answer"


def test_strong_pull_keeps_a_fine_tune_near_its_start():
    rng = np.random.default_rng(4)
    diffs, w0 = rng.normal(size=(20, 4)), rng.normal(size=4)
    assert np.linalg.norm(bt.fit(diffs, l2=1e6, w0=w0) - w0) < 1e-3
    assert np.linalg.norm(bt.fit(diffs, l2=1e-2, w0=w0) - w0) > 0.1


def test_accuracy_counts_ties_as_half_and_rejects_empty():
    scores = np.array([3.0, 1.0, 1.0])
    assert bt.pairwise_accuracy(scores, np.array([[0, 1], [1, 2], [2, 0]])) == pytest.approx(1.5 / 3)
    with pytest.raises(ValueError):
        bt.pairwise_accuracy(scores, np.zeros((0, 2), dtype=int))


def test_fit_needs_positive_l2():
    with pytest.raises(ValueError):
        bt.fit(np.ones((2, 2)), l2=0.0)
