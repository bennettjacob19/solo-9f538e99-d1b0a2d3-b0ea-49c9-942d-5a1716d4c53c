"""A small binary logistic-regression classifier implemented with NumPy only.

Weights are carried across rounds: ``weights``/``bias`` survive after a round
finishes and the next round continues training from them.

Concurrency note
----------------
The expensive gradient math runs in a worker thread (``asyncio.to_thread``),
but :meth:`compute_batch` is **pure**: it reads the current parameters and
returns the proposed new parameters together with the display metrics without
mutating the classifier.  The event loop commits the result via
:meth:`apply_update` only after checking the round generation, so a late
result from a cancelled/failed old round can never touch the parameters of a
new round.  Failed rounds additionally restore a checkpoint taken at round
open, which rolls back every committed step of that round.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LEARNING_RATE = 0.05


@dataclass
class TrainResult:
    batch_size: int
    loss: float
    accuracy: float


@dataclass(frozen=True)
class ClassifierCheckpoint:
    """Immutable-in-practice snapshot of the last confirmed-good model."""

    weights: np.ndarray
    bias: float
    update_steps: int


class LogisticClassifier:
    def __init__(self, n_features: int = 4) -> None:
        # Deterministic initial weights so cross-round continuity is testable.
        self.weights = np.zeros(n_features, dtype=np.float64)
        self.bias = 0.0
        self.update_steps = 0

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-(x @ self.weights + self.bias)))

    # ----------------------------------------------------------- checkpoint
    def checkpoint(self) -> ClassifierCheckpoint:
        return ClassifierCheckpoint(
            weights=self.weights.copy(),
            bias=float(self.bias),
            update_steps=int(self.update_steps),
        )

    def restore(self, checkpoint: ClassifierCheckpoint) -> None:
        """Roll parameters and the cumulative step counter back."""
        self.weights = checkpoint.weights.copy()
        self.bias = float(checkpoint.bias)
        self.update_steps = int(checkpoint.update_steps)

    # ------------------------------------------------------------- training
    def compute_batch(
        self, x: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, float, TrainResult]:
        """One gradient-descent step as a pure function of current params.

        Returns ``(new_weights, new_bias, metrics)`` and does **not** mutate
        ``self``.  Safe to run inside a worker thread for an old round whose
        result may later be discarded.
        """
        batch_size = x.shape[0]
        probs = self.predict_proba(x)
        # Mean binary cross-entropy for display only.
        eps = 1e-12
        loss = float(
            -np.mean(y * np.log(probs + eps) + (1.0 - y) * np.log(1.0 - probs + eps))
        )
        grad_w = (x.T @ (probs - y)) / batch_size
        grad_b = float(np.mean(probs - y))
        new_weights = self.weights - LEARNING_RATE * grad_w
        new_bias = self.bias - LEARNING_RATE * grad_b
        accuracy = float(np.mean(((probs >= 0.5).astype(int) == y).astype(float)))
        return new_weights, new_bias, TrainResult(
            batch_size=batch_size, loss=loss, accuracy=accuracy
        )

    def apply_update(self, new_weights: np.ndarray, new_bias: float) -> None:
        """Commit a previously computed step on the event loop."""
        self.weights = np.asarray(new_weights, dtype=np.float64)
        self.bias = float(new_bias)
        self.update_steps += 1

    def train_batch(self, x: np.ndarray, y: np.ndarray) -> TrainResult:
        """One gradient-descent step; works for full and short tail batches.

        Mutating convenience wrapper kept for callers/tests that do not need
        the transactional round machinery.
        """
        new_weights, new_bias, result = self.compute_batch(x, y)
        self.apply_update(new_weights, new_bias)
        return result

    def snapshot(self) -> dict:
        return {
            "weights": [float(w) for w in self.weights],
            "bias": float(self.bias),
            "update_steps": self.update_steps,
        }
