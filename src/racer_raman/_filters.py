"""Small filters: a running median, and a count of the marked pixels beside each."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def running_median(values: np.ndarray, width: int) -> np.ndarray:
    """Median of ``width`` neighboring values along a line.

    The first and the last value are repeated beyond the ends, as with
    ``mode="nearest"`` of ``scipy.ndimage.median_filter``.  They are added
    here because SciPy 1.15 returns zeros for a line that is shorter than
    half the width.
    """

    beyond = width // 2
    extended = np.pad(values, beyond, mode="edge")
    filtered = ndi.median_filter(extended, size=width, mode="nearest")
    return filtered[beyond : beyond + values.size]


def marked_beside(marked: np.ndarray) -> np.ndarray:
    """How many of the pixels directly above, below, left and right are marked."""

    marked = marked.astype(np.int8)
    count = np.zeros_like(marked)
    count[1:] += marked[:-1]
    count[:-1] += marked[1:]
    count[:, 1:] += marked[:, :-1]
    count[:, :-1] += marked[:, 1:]
    return count
