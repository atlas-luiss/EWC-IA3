"""Nearest-class-mean classifier and continual learning metrics."""
from __future__ import annotations

from typing import Sequence

import numpy as np


class NearestClassMean:
    """Cosine nearest-class-mean (NCM) classifier on the features of the adapted model.

    Each class is represented by the mean feature of its training images, computed once,
    after the task that introduces the class. A test image is assigned to the class whose
    mean has the highest cosine similarity with its feature.
    """

    def __init__(self) -> None:
        self.means: dict[int, np.ndarray] = {}

    def add_classes(self, features: np.ndarray, labels: np.ndarray) -> None:
        """Store the mean feature of every class in ``labels``."""
        x = features.astype(np.float64)
        for c in np.unique(labels):
            self.means[int(c)] = x[labels == c].mean(axis=0)

    def predict(self, features: np.ndarray, classes: Sequence[int]) -> np.ndarray:
        """Assign each feature to one of ``classes``."""
        x = features.astype(np.float64)
        means = np.vstack([self.means[int(c)] for c in classes])
        x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)
        means = means / (np.linalg.norm(means, axis=1, keepdims=True) + 1e-8)
        return np.asarray(classes, dtype=np.int64)[np.argmax(x @ means.T, axis=1)]


def task_accuracies(labels: np.ndarray, preds: np.ndarray, tasks: Sequence[Sequence[int]]) -> list[float]:
    """Accuracy on the test images of each task (predictions range over all seen classes)."""
    accuracies = []
    for classes in tasks:
        mask = np.isin(labels, np.asarray(classes, dtype=np.int64))
        accuracies.append(float(np.mean(preds[mask] == labels[mask])) if mask.any() else 0.0)
    return accuracies


class StreamMetrics:
    """Final average accuracy A_T and average forgetting F_T along a stream.

    After each task t, ``update`` receives a_{t,i}, the accuracy on every seen task i <= t.
    A_t is their mean. F_t averages, over the tasks i < t, the drop from the best earlier
    accuracy, max_{t' < t} a_{t',i} - a_{t,i}, counted as zero when there is no drop.
    """

    def __init__(self) -> None:
        self.matrix: list[list[float]] = []
        self.best: list[float] = []

    def update(self, accuracies: list[float]) -> tuple[float, float]:
        """Add the accuracies on all seen tasks after the current one; return (A_t, F_t)."""
        drops = [max(self.best[i] - accuracies[i], 0.0) for i in range(len(accuracies) - 1)]
        self.best = [max(b, a) for b, a in zip(self.best, accuracies, strict=False)] + accuracies[len(self.best):]
        self.matrix.append(list(accuracies))
        return float(np.mean(accuracies)), float(np.mean(drops)) if drops else 0.0
