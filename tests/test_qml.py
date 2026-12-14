"""Trainable variational quantum classifier."""
import numpy as np
from algorithms.qml_classifier import (
    train_classifier, predict, predict_raw, n_params, XOR_X, XOR_Y, make_circle_dataset)


def test_xor_is_learned_perfectly():
    for seed in range(3):
        r = train_classifier(seed=seed, layers=1, restarts=6, iters=150)
        assert r["accuracy"] == 1.0
        assert r["predictions"] == [-1, 1, 1, -1]
        assert r["final_loss"] < 1e-4


def test_raw_score_bounded_and_matches_sign():
    params = np.random.default_rng(0).uniform(0, 2 * np.pi, n_params(1))
    for x in XOR_X:
        s = predict_raw(x, params, layers=1)
        assert -1 - 1e-9 <= s <= 1 + 1e-9
        assert predict(x, params, layers=1) == (1 if s >= 0 else -1)


def test_generalizes_to_a_held_out_circle_dataset():
    X, y = make_circle_dataset(n=24, seed=1)
    Xtr, ytr = X[:16], y[:16]
    Xte, yte = X[16:], y[16:]
    r = train_classifier(X=Xtr, y=ytr, layers=1, restarts=4, iters=80, seed=2)
    params = np.array(r["params"])
    test_preds = np.array([predict(x, params, layers=1) for x in Xte])
    assert np.mean(test_preds == yte) >= 0.6     # better than coin-flip on held-out points


def test_more_layers_gives_more_trainable_parameters():
    assert n_params(1) == 4 and n_params(2) == 8
