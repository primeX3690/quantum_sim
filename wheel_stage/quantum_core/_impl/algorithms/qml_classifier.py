"""
qml_classifier.py
--------------------
A trainable Variational Quantum Classifier (VQC) -- the standard "quantum
machine learning" building block (see e.g. Farhi & Neven, 2018; Schuld et
al., 2020). Built from scratch on this engine's own 2-qubit statevector and
trained with the same from-scratch parameter-shift + Adam optimizer used by
VQE (core_engine/optimize_utils.py). No quantum SDK, no ML library (no
PyTorch/TensorFlow/scikit-learn) -- training is plain NumPy.

Pipeline, for a 2-feature input x = (x1, x2):
  1. Angle encoding: RY(x1*pi) on qubit 0, RY(x2*pi) on qubit 1. Classical
     data enters the circuit as rotation angles.
  2. Variational ansatz (trainable): one or more layers of
     [RY(q0,a), RY(q1,b), CNOT(0,1), RY(q0,c), RY(q1,d)] -- the entangling
     CNOT is what lets the model separate non-linearly-separable data like
     XOR, which a single linear classical unit cannot.
  3. Read-out: measure <Z> on qubit 0, a continuous value in [-1, 1];
     classify as +1 if positive else -1.
  4. Training: minimize mean-squared error between <Z> and the true label
     over the dataset, via parameter-shift gradients (exact, since every
     gate is RY) descended with Adam, multiple random restarts.

Honest scope: this is a toy, 2-qubit classifier for small illustrative
datasets (XOR, a small circle-boundary set) -- it demonstrates the
mechanism (encode -> entangle -> measure -> train), not a competitive ML
model, and makes no "quantum advantage" claim.
"""
import numpy as np
from quantum_core._impl.core_engine.statevector import QuantumState
from quantum_core._impl.core_engine.optimize_utils import adam_minimize_restarts

# Classic non-linearly-separable toy dataset (binary XOR), features in
# {0, 1} (fed through angle encoding as x*pi, so 0 -> |0>, 1 -> |1> state).
XOR_X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
XOR_Y = np.array([-1.0, 1.0, 1.0, -1.0])


def n_params(layers=1):
    return 4 * layers


def _circuit_state(x, params, layers=1):
    qs = QuantumState(2)
    qs.apply_ry(0, x[0] * np.pi)
    qs.apply_ry(1, x[1] * np.pi)
    for l in range(layers):
        a, b, c, d = list(params[4 * l:4 * l + 4])
        qs.apply_ry(0, a)
        qs.apply_ry(1, b)
        qs.apply_cnot(0, 1)
        qs.apply_ry(0, c)
        qs.apply_ry(1, d)
    return qs


def predict_raw(x, params, layers=1):
    """<Z> on qubit 0: a continuous score in [-1, 1]."""
    qs = _circuit_state(x, params, layers)
    p0, p1, _ = _z_expectation_parts(qs)
    return p0 - p1


def _z_expectation_parts(qs):
    probs = qs.probabilities().reshape(2, 2)      # [qubit0][qubit1]
    return float(probs[0].sum()), float(probs[1].sum()), None


def predict(x, params, layers=1):
    return 1 if predict_raw(x, params, layers) >= 0 else -1


def _mse_loss(params, X, y, layers=1):
    preds = np.array([predict_raw(x, params, layers) for x in X])
    return float(np.mean((preds - y) ** 2))


def train_classifier(X=XOR_X, y=XOR_Y, layers=1, restarts=6, iters=150, lr=0.3, seed=0):
    """Train the VQC on (X, y). Returns params + training diagnostics
    (final loss, training accuracy, per-point predictions)."""
    cost = lambda p: _mse_loss(p, X, y, layers)
    params, loss = adam_minimize_restarts(cost, n_params=n_params(layers),
                                          restarts=restarts, iters=iters, lr=lr, seed=seed)
    preds = np.array([predict(x, params, layers) for x in X])
    accuracy = float(np.mean(preds == y))
    return {
        "params": params.tolist(), "final_loss": loss, "accuracy": accuracy,
        "predictions": preds.tolist(), "labels": y.tolist(),
        "raw_scores": [predict_raw(x, params, layers) for x in X],
    }


def make_circle_dataset(n=40, radius=0.5, seed=0):
    """A second, slightly bigger toy dataset: points in [0,1]^2, label +1
    inside a circle of the given radius centered at (0.5, 0.5), else -1 --
    another standard non-linear toy benchmark for a VQC."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, size=(n, 2))
    y = np.where(np.sum((X - 0.5) ** 2, axis=1) < radius ** 2 / 4, 1.0, -1.0)
    return X, y
