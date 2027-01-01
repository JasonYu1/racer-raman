"""Where the light falls on the detector, and how it is spread over the rows.

Array functions behind Step 4 of Algorithm S1 of the article and two of its
inputs, the optical trace and the instrumental background.  "Light" is an
average open-shutter image with the dark image subtracted, of shape
``(detector rows, detector columns)``, in ADU.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import lfilter

from ._filters import running_median

__all__ = ["locate_trace"]

# Largest share of the light outside the lit rows that may be left unexplained
# for the estimate of the readout light to be used.
_READOUT_LIGHT_UNEXPLAINED = 0.2
# Rows averaged before the size of the light outside the lit rows is taken, so
# that detector noise hardly counts as light.
_ROWS_AVERAGED = 5
# Rows that a trace may cover at most, for telling its light from light that
# was collected during the readout.
_WIDEST_TRACE_ROWS = 41


def usual_half_width(n_rows: int) -> int:
    """Rows on either side of the center that hold the light of a trace."""

    # a small detector region keeps a third of its rows outside
    return min(20, (n_rows - 1) // 3)


def column_level(
    image: np.ndarray,
    trace_mask: np.ndarray,
    width: int,
) -> np.ndarray:
    """Median of each column outside the trace, median filtered along columns."""

    level = np.empty(image.shape[1], dtype=np.float64)
    for column in range(image.shape[1]):
        level[column] = float(np.median(image[~trace_mask[:, column], column]))
    return running_median(level, width)


def trace_rows(center: np.ndarray, n_rows: int, half_width: int) -> np.ndarray:
    """Rows within ``half_width`` of the center, as a mask.

    The first and last detector row are left out: an event that touches the
    edge of the detector is only partly recorded and is never corrected.
    """

    rows = np.arange(n_rows)[:, None]
    mask = np.abs(rows - np.asarray(center)[None, :]) <= half_width
    mask[0] = False
    mask[-1] = False
    return mask


def _half_light_rows(
    light: np.ndarray,
    center: np.ndarray,
    half_width: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Row that splits the light near ``center`` in half, and that light."""

    rows = np.arange(light.shape[0], dtype=np.float64)
    near = np.abs(rows[:, None] - np.rint(center)[None, :]) <= half_width
    total = np.cumsum(np.where(near, light, 0.0), axis=0)
    amount = total[-1]
    split = np.asarray(center, dtype=np.float64).copy()
    for column in np.flatnonzero(amount > 0.0):
        # the sum up to a row ends at the far edge of that row
        split[column] = np.interp(
            0.5 * amount[column], total[:, column], rows + 0.5
        )
    return split, amount


def locate_trace(
    light_adu: np.ndarray,
    *,
    half_width_rows: int = 20,
    averaging_width_columns: int = 41,
    smoothing_width_columns: int = 101,
    smoothing_sigma_columns: float = 12.0,
) -> np.ndarray:
    """Detector row at the center of the optical trace, one per column.

    ``light_adu`` is an average open-shutter image without the dark image and
    without light that does not grow with the exposure time.  An example is
    the average image of the sample, or of a white-light source, at a longer
    exposure minus the one at a shorter exposure.

    The center splits the light of a column in half.  Only light within
    ``half_width_rows`` rows of the center counts, so the search is repeated
    from the center it found until it stays put.  It starts once from the
    brightest row of each column and once from the brightest row of all
    columns together, and keeps the result with more light in the trace.  The
    first start follows a trace that crosses the detector at an angle, the
    second is not misled where a stretch of columns holds little light.
    """

    light = np.asarray(light_adu, dtype=np.float64)
    if light.ndim != 2 or 0 in light.shape or np.any(~np.isfinite(light)):
        raise ValueError("light_adu must be a finite 2-D image")
    n_rows, n_columns = light.shape
    light = ndi.uniform_filter1d(
        light, averaging_width_columns, axis=1, mode="nearest"
    )
    light = np.clip(light, 0.0, None)

    def smooth(center: np.ndarray) -> np.ndarray:
        return ndi.gaussian_filter1d(
            running_median(center, smoothing_width_columns),
            sigma=smoothing_sigma_columns,
            mode="nearest",
        )

    brightest = float(np.argmax(light.sum(axis=1)))
    starts = (
        np.full(n_columns, brightest),
        smooth(np.argmax(light, axis=0).astype(np.float64)),
    )
    best_amount = -np.inf
    best = starts[0]
    for center in starts:
        for _ in range(30):
            split, amount = _half_light_rows(light, center, half_width_rows)
            moved = smooth(split)
            settled = np.array_equal(np.rint(moved), np.rint(center))
            center = moved
            if settled:
                break
        _, amount = _half_light_rows(light, center, half_width_rows)
        if amount.sum() > best_amount * (1.0 + 1e-9) or best_amount < 0.0:
            best_amount, best = float(amount.sum()), center
    return np.clip(np.rint(best), 0, n_rows - 1).astype(np.intp)


def measured_profile(
    light: np.ndarray,
    trace_mask: np.ndarray,
    level: np.ndarray,
    width: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Row profile of each column and the light it was measured from.

    ``level`` is the light outside the trace.  A column without light gets the
    same share in every row of its trace.
    """

    signal = np.clip(light - level[None, :], 0.0, None) * trace_mask
    signal = ndi.uniform_filter1d(signal, size=width, axis=1, mode="nearest")
    signal *= trace_mask
    amount = signal.sum(axis=0)
    even = trace_mask / np.maximum(trace_mask.sum(axis=0), 1)[None, :]
    profile = np.divide(
        signal,
        amount[None, :],
        out=even.astype(np.float64),
        where=amount[None, :] > 0.0,
    )
    return profile, amount


def own_profile_weight(
    amount: np.ndarray,
    dark_variance: np.ndarray,
    trace_mask: np.ndarray,
    *,
    minimum_snr: float,
    full_snr: float,
) -> np.ndarray:
    """How far a column relies on its own light, from 0 to 1.

    The light of the column is compared with the detector noise of one frame
    over the rows of the trace.
    """

    noise = np.sqrt(np.sum(dark_variance * trace_mask, axis=0))
    snr = np.divide(
        amount, noise, out=np.zeros_like(amount), where=noise > 0.0
    )
    return np.clip((snr - minimum_snr) / (full_snr - minimum_snr), 0.0, 1.0)


def _without_readout_light(
    light: np.ndarray,
    share: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Light collected before the readout, and light collected during it.

    Row ``r`` is read after rows ``0 .. r-1`` and passes them on its way, so
    it collects ``share`` of the light that falls on them:
    ``light[r] = signal[r] + share * sum(signal[:r])``.
    """

    total = lfilter([1.0], [1.0, share - 1.0], light, axis=0)
    signal = np.diff(total, axis=0, prepend=0.0)
    return signal, light - signal


def _column_blocks(n_columns: int) -> list[np.ndarray]:
    """Up to eight stretches of columns whose averages are nearly free of noise."""

    n_blocks = int(np.clip(n_columns // 32, 1, 8))
    return np.array_split(np.arange(n_columns), n_blocks)


def _size(rows: np.ndarray) -> float:
    """Sum of the size of the light over rows, negative light included."""

    return float(
        np.abs(ndi.uniform_filter1d(rows, _ROWS_AVERAGED, mode="constant")).sum()
    )


def light_outside_trace(light: np.ndarray, trace_mask: np.ndarray) -> float:
    """Light outside the trace relative to the light on it."""

    outside = inside = 0.0
    for columns in _column_blocks(light.shape[1]):
        part, lit = light[:, columns], trace_mask[:, columns]
        outside += _size(np.where(lit, 0.0, part).mean(axis=1))
        inside += float(np.where(lit, part, 0.0).mean(axis=1).sum())
    return outside / inside if inside > 0.0 else np.inf


def _light_outside(signal: np.ndarray, half_width: int) -> float:
    """The same for block averages, on the rows around the center of each."""

    rows = np.arange(signal.shape[0])
    outside = inside = 0.0
    for column in signal.T:
        center = np.array(
            [float(np.argmax(ndi.uniform_filter1d(column, _ROWS_AVERAGED)))]
        )
        for _ in range(20):
            moved, _ = _half_light_rows(
                np.clip(column, 0.0, None)[:, None], center, half_width
            )
            settled = bool(np.rint(moved[0]) == np.rint(center[0]))
            center = moved
            if settled:
                break
        near = np.abs(rows - np.rint(center[0])) <= half_width
        outside += _size(np.where(near, 0.0, column))
        inside += float(np.sum(column[near]))
    return outside / inside if inside > 0.0 else np.inf


def estimate_readout_light(light: np.ndarray, half_width: int) -> np.ndarray:
    """Light that falls on the detector while it is read out, from one exposure.

    Without a shutter that closes before the readout, each row read after the
    lit ones passes them on its way out and collects light there.  That
    light does not depend on the exposure time and can exceed the signal at
    short exposures.  It is proportional to the light of the rows passed, with
    one factor for the whole detector.  The factor, and the end of the
    detector that is read first, are those that leave least light outside the
    lit rows.  Where this explains less than four fifths of the light outside
    them, there is no evidence for readout light and the estimate is zero.

    A factor that is slightly wrong leaves light, or a lack of it, right
    behind the lit rows, so only the inner half of the trace counts as lit.

    The evidence lies in the rows read after the lit ones.  Where the image
    ends before a trace of the greatest width would, a wide trace looks the
    same as a narrow one with readout light behind it, and that end is not
    considered.  ``readout_light_suspected`` tells whether such light may
    have been left in.
    """

    n_rows = light.shape[0]
    rows_needed = max(2 * half_width + 1, _WIDEST_TRACE_ROWS) + _ROWS_AVERAGED
    half_width = max(1, half_width // 2)
    blocks = np.stack(
        [light[:, part].mean(axis=1) for part in _column_blocks(light.shape[1])],
        axis=1,
    )
    # a dark image that is slightly too high must not count as missing light
    offset = min(0.0, float(ndi.uniform_filter1d(blocks.mean(axis=1), 3).min()))
    without = _light_outside(blocks - offset, half_width)
    best = (without, 0.0, 1)
    for step in (1, -1):
        profile = blocks[::step] - offset
        level = ndi.uniform_filter1d(profile.mean(axis=1), _ROWS_AVERAGED)
        first_lit = int(np.argmax(level >= 0.5 * level.max()))
        if first_lit + rows_needed > n_rows:
            continue

        def left(share: float) -> float:
            return _light_outside(
                _without_readout_light(profile, share)[0], half_width
            )

        shares = np.geomspace(1.0e-3, 1.5, 65)
        found = [left(share) for share in shares]
        index = int(np.argmin(found))
        low = shares[max(index - 1, 0)]
        high = shares[min(index + 1, shares.size - 1)]
        finer = np.linspace(low, high, 41)
        found = [left(share) for share in finer]
        index = int(np.argmin(found))
        if found[index] < best[0]:
            best = (found[index], float(finer[index]), step)
    if not best[0] < _READOUT_LIGHT_UNEXPLAINED * without:
        return np.zeros_like(light)
    _, share, step = best
    _, readout = _without_readout_light(light[::step] - offset, share)
    return readout[::step] + offset


def _noise_between_rows(average: np.ndarray) -> float:
    """Difference between two rows that detector noise alone can make."""

    # some steps from one row to the next
    return 5.0 * float(np.median(np.abs(np.diff(average))))


def rises_above_noise(light: np.ndarray) -> bool:
    """Whether some rows hold more light than detector noise alone can show."""

    average = light.mean(axis=1)
    highest = float(ndi.uniform_filter1d(average, _ROWS_AVERAGED).max())
    return highest > _noise_between_rows(average)


def readout_light_suspected(light: np.ndarray) -> bool:
    """Whether the light stays level up to one end of the image only.

    Light collected during the readout does so behind the lit rows.  The light
    of a trace falls off within a few rows, also where the trace lies at the
    end of the image, and light spread over the detector is the same at both
    ends.
    """

    average = light.mean(axis=1)
    rows = ndi.uniform_filter1d(average, _ROWS_AVERAGED)
    rows = rows - min(0.0, float(rows.min()))
    noise = _noise_between_rows(average)
    half_height = 0.5 * float(rows.max() + rows.min())
    before_end = min(_ROWS_AVERAGED + 1, rows.size)
    for end in (rows, rows[::-1]):
        dim = np.flatnonzero(end[::-1] < half_height)
        bright = int(dim[0]) if dim.size else rows.size
        if 0 < bright <= min(_WIDEST_TRACE_ROWS, rows.size) // 2:
            continue  # the trace itself lies here
        if (
            end[-1] - end[0] > max(0.1 * rows.max(), noise)
            and end[-1] > 0.9 * end[-before_end]
        ):
            return True
    return False
