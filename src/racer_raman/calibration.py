"""Array-only calibration from independent dark and sample frame stacks."""

from __future__ import annotations

import os
import sys
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import nnls

from ._filters import marked_beside
from .charge_prior import select_charge_prior
from .image import ImageModel, ParticlePrior, build_image_model
from .optical_profile import (
    column_level,
    estimate_readout_light,
    light_outside_trace,
    locate_trace,
    measured_profile,
    own_profile_weight,
    readout_light_suspected,
    rises_above_noise,
    trace_rows,
    usual_half_width,
)
from .spectrum import SpectrumCalibration, build_spectrum_calibration

__all__ = [
    "EventRate",
    "ImageCalibration",
    "ProjectedEvents",
    "SpectrumDarkCalibration",
    "TemporalStatistics",
    "calibrate_image",
    "calibrate_spectrum_dark",
    "calibrate_spectrum_reference",
    "estimate_temporal_statistics",
    "fit_event_rate",
    "fit_instrument_background",
    "project_image_events",
]

# Image frames are read this many at a time: 50 MB each for a detector of
# 256 rows and 2,000 columns, in double precision.
_IMAGE_FRAME_BATCH = 12

# With this many dark events, one new event in a hundred is larger than all of
# them.
_RELIABLE_DARK_EVENTS = 100

# More connected pixels than a particle leaves: the largest event of the article
# covers about 260.
_LARGER_THAN_A_PARTICLE = 1000

# An average event of the article has this many pixels directly beside exactly
# one of its pixels, and beside two or more, its own among them.
_ARTICLE_NEIGHBORS_PER_EVENT = (11.0, 9.0)

# In a column with little light from the sample, other light passes for particle
# charge from about five noise units on.  The warning comes before that.
_MUCH_OTHER_LIGHT = 3.0

# Gain of the camera of the article, in electrons per ADU.
_ARTICLE_GAIN_E_PER_ADU = 0.7


@dataclass(frozen=True)
class ImageCalibration:
    """Calibrated background, image model, and dark-frame diagnostics."""

    background_adu: np.ndarray
    model: ImageModel
    dark_master_adu: np.ndarray
    dark_variance_adu2: np.ndarray
    dark_frame_offsets_adu: np.ndarray
    # The light that is left outside the trace once background_adu, the dark
    # image plus the instrumental background, is subtracted; one value per
    # column.
    diffuse_photo_adu: np.ndarray
    # Events found in all closed-shutter frames given.
    n_dark_events: int
    n_dark_event_pixels: int
    # The detector row at the center of the lit rows, one value per column.
    trace_center_rows: np.ndarray | None = None

    def __post_init__(self) -> None:
        background = np.array(self.background_adu, dtype=np.float64, copy=True)
        master = np.array(self.dark_master_adu, dtype=np.float64, copy=True)
        variance = np.array(self.dark_variance_adu2, dtype=np.float64, copy=True)
        offsets = np.array(
            self.dark_frame_offsets_adu,
            dtype=np.float64,
            copy=True,
        )
        if not isinstance(self.model, ImageModel):
            raise TypeError("model must be ImageModel")
        if background.ndim != 2 or background.shape != self.model.profile.shape:
            raise ValueError("background_adu must match the image model")
        if master.shape != background.shape or variance.shape != background.shape:
            raise ValueError("dark master and variance must match background_adu")
        if np.any(~np.isfinite(background)) or np.any(~np.isfinite(master)):
            raise ValueError("background and dark master must be finite")
        if np.any(~np.isfinite(variance)) or np.any(variance <= 0):
            raise ValueError("dark variance must be finite and positive")
        if offsets.ndim != 1 or offsets.size < 3 or np.any(~np.isfinite(offsets)):
            raise ValueError("dark frame offsets must contain at least three values")
        event_count = _nonnegative_integer("n_dark_events", self.n_dark_events)
        event_pixels = _nonnegative_integer(
            "n_dark_event_pixels",
            self.n_dark_event_pixels,
        )
        if event_pixels < event_count:
            raise ValueError("n_dark_event_pixels cannot be smaller than n_dark_events")
        if self.trace_center_rows is not None:
            center = np.array(self.trace_center_rows, dtype=np.intp, copy=True)
            if center.shape != (background.shape[1],):
                raise ValueError("trace_center_rows must have one row per column")
            center.setflags(write=False)
            object.__setattr__(self, "trace_center_rows", center)
        for array in (background, master, variance, offsets):
            array.setflags(write=False)
        object.__setattr__(self, "background_adu", background)
        object.__setattr__(self, "dark_master_adu", master)
        object.__setattr__(self, "dark_variance_adu2", variance)
        object.__setattr__(self, "dark_frame_offsets_adu", offsets)
        object.__setattr__(self, "n_dark_events", event_count)
        object.__setattr__(self, "n_dark_event_pixels", event_pixels)


@dataclass(frozen=True)
class TemporalStatistics:
    """Robust per-column temporal location and variance."""

    master_adu: np.ndarray
    variance_adu2: np.ndarray
    frame_offsets_adu: np.ndarray
    valid_counts: np.ndarray

    def __post_init__(self) -> None:
        master = np.array(self.master_adu, dtype=np.float64, copy=True)
        variance = np.array(self.variance_adu2, dtype=np.float64, copy=True)
        offsets = np.array(self.frame_offsets_adu, dtype=np.float64, copy=True)
        counts_raw = np.asarray(self.valid_counts)
        if master.ndim != 1 or master.size == 0:
            raise ValueError("master_adu must be a nonempty 1-D array")
        if variance.shape != master.shape:
            raise ValueError("variance_adu2 must match master_adu")
        if np.any(~np.isfinite(master)):
            raise ValueError("master_adu must be finite")
        if np.any(~np.isfinite(variance)) or np.any(variance <= 0):
            raise ValueError("variance_adu2 must be finite and positive")
        if offsets.ndim != 1 or offsets.size < 3:
            raise ValueError("frame_offsets_adu must contain at least three frames")
        if np.any(~np.isfinite(offsets)):
            raise ValueError("frame_offsets_adu must be finite")
        if counts_raw.shape != master.shape or counts_raw.dtype.kind not in "uif":
            raise ValueError("valid_counts must be numeric and match master_adu")
        counts_float = np.asarray(counts_raw, dtype=np.float64)
        if (
            np.any(~np.isfinite(counts_float))
            or np.any(counts_float < 0)
            or np.any(counts_float != np.floor(counts_float))
            or np.any(counts_float > offsets.size)
        ):
            raise ValueError(
                "valid_counts must contain whole counts between zero and frame count"
            )
        counts = counts_float.astype(np.int32)
        for array in (master, variance, offsets, counts):
            array.setflags(write=False)
        object.__setattr__(self, "master_adu", master)
        object.__setattr__(self, "variance_adu2", variance)
        object.__setattr__(self, "frame_offsets_adu", offsets)
        object.__setattr__(self, "valid_counts", counts)


@dataclass(frozen=True)
class SpectrumDarkCalibration:
    """Closed-shutter temporal statistics and empirical particle prior."""

    temporal: TemporalStatistics
    particle_calibration: SpectrumCalibration

    def __post_init__(self) -> None:
        if not isinstance(self.temporal, TemporalStatistics):
            raise TypeError("temporal must be TemporalStatistics")
        if not isinstance(self.particle_calibration, SpectrumCalibration):
            raise TypeError("particle_calibration must be SpectrumCalibration")
        if self.temporal.master_adu.size < 1:
            raise ValueError("dark calibration must contain detector columns")

    @property
    def master_adu(self) -> np.ndarray:
        """Per-column closed-shutter level."""

        return self.temporal.master_adu

    @property
    def variance_adu2(self) -> np.ndarray:
        """Per-column closed-shutter variance."""

        return self.temporal.variance_adu2


@dataclass(frozen=True)
class ProjectedEvents:
    """Particle events measured in image-mode dark frames, summed down the rows.

    ``column_charges_adu`` holds the charge each event left in each detector
    column it crossed, one event after another.  ``event_widths`` holds the
    number of columns each event crossed, so the widths sum to the number of
    charges.  Build it with ``project_image_events``; to keep one for later,
    save the two arrays and pass them back to this class.
    """

    column_charges_adu: np.ndarray
    event_widths: np.ndarray

    def __post_init__(self) -> None:
        charges = np.array(self.column_charges_adu, dtype=np.float64, copy=True)
        widths_raw = np.asarray(self.event_widths)
        if charges.ndim != 1 or charges.size == 0:
            raise ValueError("column_charges_adu must be a nonempty 1-D array")
        if np.any(~np.isfinite(charges)) or np.any(charges <= 0.0):
            raise ValueError("column_charges_adu must be finite and positive")
        if (
            widths_raw.ndim != 1
            or widths_raw.size == 0
            or widths_raw.dtype.kind not in "uif"
        ):
            raise ValueError("event_widths must be a nonempty 1-D numeric array")
        widths_float = np.asarray(widths_raw, dtype=np.float64)
        if (
            np.any(~np.isfinite(widths_float))
            or np.any(widths_float < 1.0)
            or np.any(widths_float != np.floor(widths_float))
        ):
            raise ValueError("event_widths must contain whole counts of at least one")
        widths = widths_float.astype(np.int64)
        if int(widths.sum()) != charges.size:
            raise ValueError(
                "event_widths must sum to the number of column charges"
            )
        for array in (charges, widths):
            array.setflags(write=False)
        object.__setattr__(self, "column_charges_adu", charges)
        object.__setattr__(self, "event_widths", widths)

    @property
    def n_events(self) -> int:
        """Number of particle events."""

        return int(self.event_widths.size)


@dataclass(frozen=True)
class EventRate:
    """Particle events per row-summed frame, as a line in the exposure time.

    The rate is never taken below ``floor_events_per_frame``, so a short
    exposure whose dark frames happened to hold no event still has a prior.
    Build it with ``fit_event_rate``.

    A frame of more detector columns catches more events, so the rate belongs
    to one detector width.  ``detector_columns`` records that width, and a
    calibration refuses a rate fitted on another.  Leave it ``None`` only for
    a line whose width is known to match.
    """

    intercept_events_per_frame: float
    slope_events_per_frame_per_second: float
    floor_events_per_frame: float
    detector_columns: int | None = None

    def __post_init__(self) -> None:
        for name in (
            "intercept_events_per_frame",
            "slope_events_per_frame_per_second",
            "floor_events_per_frame",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
            object.__setattr__(self, name, value)
        if self.detector_columns is not None:
            object.__setattr__(
                self,
                "detector_columns",
                _positive_integer("detector_columns", self.detector_columns),
            )

    def events_per_frame(self, exposure_ms: float) -> float:
        """Expected particle events in one frame of the given exposure."""

        seconds = _positive_float("exposure_ms", exposure_ms) / 1000.0
        line = (
            self.intercept_events_per_frame
            + self.slope_events_per_frame_per_second * seconds
        )
        return float(max(line, self.floor_events_per_frame))


def _validated_stack(stack_adu: np.ndarray) -> np.ndarray:
    raw = np.asarray(stack_adu)
    if raw.ndim != 2 or raw.shape[0] < 3 or raw.shape[1] < 1:
        raise ValueError(
            "stack_adu must have shape (at least three frames, detector columns)"
        )
    if raw.dtype.kind not in "uif":
        raise ValueError("stack_adu must contain numeric detector values")
    return np.asarray(raw, dtype=np.float64)


def _positive_float(name: str, value: float) -> float:
    result = float(value)
    if not np.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _nearly_saturated_adu(saturation_adu: float) -> float:
    """Level from which a pixel counts as nearly saturated."""

    # 60,000 ADU for the 16-bit camera of the article
    return saturation_adu * 60000.0 / 65535.0


def _warn_caller(message: str, category: type[Warning] = UserWarning) -> None:
    """Warn at the line outside this package that led here.

    The public functions call one another, so a fixed stack level would name
    a line of the package for some routes and the caller's for others.
    """

    package = os.path.dirname(os.path.abspath(__file__))
    level = 2
    frame = sys._getframe(1)
    while frame is not None and (
        os.path.dirname(os.path.abspath(frame.f_code.co_filename)) == package
        # the __init__ of a dataclass is generated and has no file
        or frame.f_globals.get("__package__") == __package__
    ):
        frame = frame.f_back
        level += 1
    if frame is None:
        # Every caller sits in the package folder, as a script run from there
        # does.  Name the outermost line rather than a level past the stack.
        level -= 1
    warnings.warn(message, category, stacklevel=level)


def _positive_integer(name: str, value: int) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise ValueError(f"{name} must be a positive integer")
    result = int(value)
    if result < 1:
        raise ValueError(f"{name} must be a positive integer")
    return result


def _nonnegative_integer(name: str, value: int) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise ValueError(f"{name} must be a nonnegative integer")
    result = int(value)
    if result < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return result


def _validated_image_stack(name: str, stack_adu: np.ndarray) -> np.ndarray:
    return _read_images(name, _image_frames(name, stack_adu), slice(None))


def _image_frames(name: str, stack_adu: Any) -> Any:
    """A stack of images, checked but not read.

    It may be an array or anything indexed the same way, such as a Zarr or
    HDF5 dataset, so that a long stack is never held in memory whole.
    """

    if not hasattr(stack_adu, "shape") or not hasattr(stack_adu, "dtype"):
        stack_adu = np.asarray(stack_adu)
    shape = tuple(stack_adu.shape)
    if len(shape) != 3 or shape[0] < 3 or min(shape[1:]) < 1:
        raise ValueError(
            f"{name} must have shape "
            "(at least three frames, detector rows, detector columns)"
        )
    if np.dtype(stack_adu.dtype).kind not in "uif":
        raise ValueError(f"{name} must contain numeric detector values")
    return stack_adu


def _read_images(name: str, frames: Any, index: slice | np.ndarray) -> np.ndarray:
    """Some frames of a stack, in double precision."""

    if isinstance(index, slice):
        data = np.asarray(frames[index], dtype=np.float64)
    else:
        data = np.stack(
            [np.asarray(frames[int(frame)], dtype=np.float64) for frame in index]
        )
    if np.any(~np.isfinite(data)):
        raise ValueError(f"{name} must contain finite detector values")
    return data


def _evenly_spaced_indices(n_frames: int, maximum: int) -> np.ndarray:
    """Pick at most ``maximum`` evenly spaced frame indices, odd where possible.

    An odd count keeps every pilot median an actual sample rather than the
    mean of two, which matters because the master dark is a median.
    """

    count = min(int(n_frames), int(maximum))
    if count > 1 and count % 2 == 0:
        count -= 1
    return np.unique(np.linspace(0, int(n_frames) - 1, count, dtype=int))


def _grid_offsets(
    frames_adu: np.ndarray,
    reference_adu: np.ndarray,
    *,
    stride: int,
) -> np.ndarray:
    """Robust scalar offset per frame, from a spatially thinned pixel grid."""

    thinned = frames_adu[:, ::stride, ::stride] - reference_adu[::stride, ::stride]
    return np.median(thinned, axis=(1, 2))


@dataclass(frozen=True)
class _DarkEvents:
    """The pixels of all events in one closed-shutter stack.

    Every field is one entry per event pixel, except ``size`` and ``places``,
    which are one entry per connected component.  ``beside`` says how many of
    the pixels directly above, below, left and right of an event pixel belong
    to the event as well.  ``places`` counts the detector pixels, hit or not,
    directly beside exactly one pixel of the event, and beside two or more.
    """

    charge_adu: np.ndarray
    zscore: np.ndarray
    row: np.ndarray
    beside: np.ndarray
    frame: np.ndarray
    at_ceiling: np.ndarray
    size: np.ndarray
    places: np.ndarray


@dataclass(frozen=True)
class _DarkSettings:
    """How the dark image, the detector noise and the events are measured."""

    mad_to_sigma: float
    pilot_frames: int
    offset_stride: int
    variance_clip_sigma: float
    minimum_sigma_adu: float
    saturation_adu: float
    seed_sigma: float
    growth_sigma: float
    ceiling_adu: float


@dataclass(frozen=True)
class _DarkStack:
    """What one closed-shutter image stack gives."""

    n_frames: int
    master_adu: np.ndarray
    scale_adu: np.ndarray
    variance_adu2: np.ndarray
    offsets_adu: np.ndarray
    events: _DarkEvents


def _master_dark(
    name: str,
    frames_adu: Any,
    *,
    pilot_frames: int,
    offset_stride: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Median of offset-corrected pilot frames, and those frames."""

    index = _evenly_spaced_indices(int(frames_adu.shape[0]), pilot_frames)
    pilot = _read_images(name, frames_adu, index)
    offsets = _grid_offsets(pilot, np.median(pilot, axis=0), stride=offset_stride)
    pilot = pilot - offsets[:, None, None]
    return np.median(pilot, axis=0), pilot


def _measure_dark_stack(
    name: str,
    frames_adu: Any,
    settings: _DarkSettings,
) -> _DarkStack:
    """Dark image, detector noise and particle events of one stack, in ADU.

    Step 2 of Algorithm S1 and the events of Step 3.  Evenly spaced pilot
    frames give the dark image and a robust noise scale per pixel.  Every
    frame then contributes to the variance and is searched for events.  The
    frames are read a few at a time.
    """

    n_frames = int(frames_adu.shape[0])
    master, pilot = _master_dark(
        name,
        frames_adu,
        pilot_frames=settings.pilot_frames,
        offset_stride=settings.offset_stride,
    )
    n_pilot = int(pilot.shape[0])
    residual = pilot - master[None, :, :]
    centre = np.median(residual, axis=0, keepdims=True)
    sigma = settings.mad_to_sigma * np.median(np.abs(residual - centre), axis=0)
    del pilot, residual
    measured = sigma[np.isfinite(sigma) & (sigma > 0)]
    if measured.size == 0:
        raise ValueError("dark frames do not contain measurable temporal variance")
    # The floor keeps a pixel whose few pilot values happen to agree from
    # calling ordinary noise an event.
    scale = np.maximum(
        sigma,
        max(float(np.median(measured)), float(settings.minimum_sigma_adu)),
    )

    offsets = np.empty(n_frames, dtype=np.float64)
    square_sum = np.zeros(master.shape, dtype=np.float64)
    retained = np.zeros(master.shape, dtype=np.int64)
    catalogue: list[tuple[tuple[Any, ...], int]] = []
    for start in range(0, n_frames, _IMAGE_FRAME_BATCH):
        batch = _read_images(
            name, frames_adu, slice(start, min(start + _IMAGE_FRAME_BATCH, n_frames))
        )
        batch_offsets = _grid_offsets(batch, master, stride=settings.offset_stride)
        offsets[start : start + batch.shape[0]] = batch_offsets
        for position, frame in enumerate(batch):
            residual = frame - batch_offsets[position] - master
            inlier = np.abs(residual) < settings.variance_clip_sigma * scale
            retained += inlier
            square_sum += np.where(inlier, np.square(residual), 0.0)
            catalogue.extend(
                (event, start + position)
                for event in _frame_events(frame, residual, scale, settings)
            )

    # A pixel whose clip keeps at most one frame falls back to its scale.
    variance = np.divide(
        square_sum,
        retained,
        out=np.square(scale),
        where=retained > 1,
    )
    # The dark image is a median of few frames; its own noise is in every
    # residual and is taken out again.
    variance = variance / (1.0 + np.pi / (2.0 * n_pilot))
    positive = variance[np.isfinite(variance) & (variance > 0)]
    if positive.size == 0:
        raise ValueError("dark frames do not contain measurable temporal variance")
    variance = np.maximum(variance, float(np.median(positive)))
    return _DarkStack(
        n_frames=n_frames,
        master_adu=master,
        scale_adu=scale,
        variance_adu2=variance,
        offsets_adu=offsets,
        events=_event_catalogue(catalogue),
    )


def _frame_events(
    frame_adu: np.ndarray,
    residual_adu: np.ndarray,
    scale_adu: np.ndarray,
    settings: _DarkSettings,
) -> list[
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, tuple[int, int]]
]:
    """Each event in one dark frame, as ``_DarkEvents`` lists them.

    An event is a connected group of pixels above the growth threshold that
    holds at least one pixel above the seed threshold.
    """

    zscore = residual_adu / scale_adu
    # a saturated pixel has no measured charge and is not counted as hit
    zscore[frame_adu >= settings.saturation_adu] = -np.inf
    seed = zscore >= settings.seed_sigma
    if not np.any(seed):
        return []
    labels, _ = ndi.label(
        zscore >= settings.growth_sigma, np.ones((3, 3), dtype=bool)
    )
    boxes = ndi.find_objects(labels)
    events = []
    for label in np.unique(labels[seed]):
        # The event with the pixels around it, as far as the detector reaches.
        box = tuple(
            slice(max(0, part.start - 1), min(size, part.stop + 1))
            for part, size in zip(boxes[int(label) - 1], labels.shape, strict=True)
        )
        hit = labels[box] == label
        beside = marked_beside(hit)
        rows, columns = np.nonzero(hit)
        rows = rows + box[0].start
        columns = columns + box[1].start
        # The charge of an event that reached the end of the converter's
        # range is a lower bound, not a measurement.
        at_ceiling = bool(np.max(frame_adu[rows, columns]) >= settings.ceiling_adu)
        events.append(
            (
                residual_adu[rows, columns],
                zscore[rows, columns],
                rows,
                beside[hit],
                at_ceiling,
                (int(np.count_nonzero(beside == 1)), int(np.count_nonzero(beside > 1))),
            )
        )
    return events


def _event_catalogue(found: list[tuple[tuple[Any, ...], int]]) -> _DarkEvents:
    """The events of a stack, each given with the frame that holds it."""

    events = [event for event, _ in found]
    sizes = np.asarray([event[0].size for event in events], dtype=np.int32)

    def joined(part: int) -> np.ndarray:
        if not events:
            return np.empty(0, dtype=np.float64)
        return np.concatenate([event[part] for event in events])

    return _DarkEvents(
        charge_adu=joined(0).astype(np.float64),
        zscore=joined(1).astype(np.float64),
        row=joined(2).astype(np.int32),
        beside=joined(3).astype(np.int8),
        frame=np.repeat(
            np.asarray([frame for _, frame in found], dtype=np.int32), sizes
        ),
        at_ceiling=np.repeat(
            np.asarray([event[4] for event in events], dtype=bool), sizes
        ),
        size=sizes,
        places=np.asarray(
            [event[5] for event in events], dtype=np.int64
        ).reshape(-1, 2),
    )


def _measured_neighbors(
    stacks: list[_DarkStack], *, gain: float
) -> tuple[tuple[float, float], tuple[float, float]]:
    """How often a pixel directly beside hit ones is hit, and its mean charge.

    Each for pixels beside exactly one hit pixel and for those beside two or
    more.  One average event of the article is counted along with those found,
    so that a stack with very few events still gives usable values.
    """

    places = np.array(_ARTICLE_NEIGHBORS_PER_EVENT)
    hits = places * ParticlePrior.neighbor_probability
    charge = hits * ParticlePrior.neighbor_mean_charge_adu
    charge *= _ARTICLE_GAIN_E_PER_ADU / gain
    measured = hits.copy()
    for stack in stacks:
        events = stack.events
        places += events.places.sum(axis=0)
        # A charge at the end of the converter's range is a lower bound.
        usable = ~events.at_ceiling & (events.charge_adu > 0.0)
        for case, of_case in enumerate((events.beside == 1, events.beside > 1)):
            hits[case] += np.count_nonzero(of_case)
            charge[case] += events.charge_adu[of_case & usable].sum()
            measured[case] += np.count_nonzero(of_case & usable)
    share, mean = hits / places, charge / measured
    return (float(share[0]), float(share[1])), (float(mean[0]), float(mean[1]))


def _pooled_particle_prior(
    stacks: list[_DarkStack],
    *,
    gain: float,
    row_smoothing_sigma: float,
    probability_floor: float,
    probability_cap: float,
    maximum_components: int,
    inner_fraction: float,
    random_seed: int,
) -> tuple[ParticlePrior, int, int]:
    """Step 3 of Algorithm S1: how often events occur, their size and charge.

    The first stack is the one at the exposure in use.  A particle deposits
    its charge at once, so the charges, the largest event, the pixels beside
    hit pixels and the spread over the rows come from the events of all stacks
    together.  How often a pixel is hit grows with the exposure and is measured
    in the first stack.
    """

    n_rows, n_columns = stacks[0].master_adu.shape
    charges, thresholds, inner = [], [], []
    for stack in stacks:
        events = stack.events
        usable = (~events.at_ceiling) & (events.charge_adu > 0.0)
        charge = events.charge_adu[usable]
        # The charge a pixel needed to pass the growth threshold: smaller
        # charges are missing from the events, and the fit allows for it.
        threshold = np.minimum(
            3.0 * charge / np.clip(events.zscore[usable], 1e-12, None),
            charge,
        )
        validation_start = int(np.ceil((1.0 - inner_fraction) * stack.n_frames))
        charges.append(charge)
        thresholds.append(threshold)
        inner.append(events.frame[usable] < max(1, validation_start))
    charge = np.concatenate(charges)
    inner_fit = np.concatenate(inner)
    sizes = np.concatenate([stack.events.size for stack in stacks])
    if sizes.size == 0:
        raise ValueError("closed-shutter stack contains no detected particle events")
    if charge.size < 2 * maximum_components:
        raise ValueError("too few event pixels to fit the charge prior")
    if not inner_fit.any() or inner_fit.all():
        inner_fit = np.arange(charge.size) % 5 != 4
    prior_fit = select_charge_prior(
        charge,
        np.concatenate(thresholds),
        inner_fit,
        maximum_components=maximum_components,
        random_seed=random_seed,
    )

    counts = [
        np.bincount(stack.events.row, minlength=n_rows).astype(np.float64)
        for stack in stacks
    ]
    row_counts = ndi.gaussian_filter1d(
        np.sum(counts, axis=0), sigma=row_smoothing_sigma, mode="nearest"
    )
    n_frames = sum(stack.n_frames for stack in stacks)
    row_probability = (row_counts + 0.5) / (n_frames * n_columns + 0.5 * n_rows)
    if len(stacks) > 1 and counts[0].sum() > 0.0:
        own_rate = counts[0].sum() / stacks[0].n_frames
        row_probability *= own_rate / (np.sum(counts) / n_frames)
    # Without the upper bound a row of hot pixels or a light leak could drive
    # the prior of a row arbitrarily close to one.
    row_probability = np.clip(row_probability, probability_floor, probability_cap)
    neighbor_probability, neighbor_charge = _measured_neighbors(stacks, gain=gain)
    prior = ParticlePrior(
        row_probability=row_probability,
        amplitude_scales_adu=np.asarray(prior_fit["scales_adu"], dtype=np.float64),
        amplitude_weights=np.asarray(prior_fit["weights"], dtype=np.float64),
        maximum_event_pixels=int(np.max(sizes)),
        neighbor_probability=neighbor_probability,
        neighbor_mean_charge_adu=neighbor_charge,
    )
    return prior, int(sizes.size), int(sizes.sum())


def _average_light(
    name: str,
    frames_adu: Any,
    dark_master_adu: np.ndarray,
    *,
    maximum_frames: int | None,
    offset_stride: int,
) -> np.ndarray:
    """Median open-shutter image less the dark image.

    The frames are first brought to one common offset, which stays in the
    result because it may be light.
    """

    n_frames = int(frames_adu.shape[0])
    index = (
        slice(None)
        if maximum_frames is None
        else _evenly_spaced_indices(n_frames, max(3, maximum_frames))
    )
    frames = _read_images(name, frames_adu, index)
    offsets = _grid_offsets(frames, dark_master_adu, stride=offset_stride)
    frames = frames - (offsets - np.median(offsets))[:, None, None]
    return np.median(frames, axis=0) - dark_master_adu


def _plain_profile_spectrum(
    frame_adu: np.ndarray,
    background_adu: np.ndarray,
    model: ImageModel,
    *,
    gain: float,
    iterations: int = 3,
) -> np.ndarray:
    """No-rejection profile-weighted extraction on the calibrated support."""

    support_y = model.support_y
    support_x = model.support_x
    weights = model.support_profile
    n_columns = int(model.profile.shape[1])
    signal = (np.asarray(frame_adu, dtype=np.float64)[support_y, support_x]
              - np.asarray(background_adu, dtype=np.float64)[support_y, support_x])
    detector = np.asarray(model.support_detector_variance_adu2, dtype=np.float64)
    variance = detector.copy()
    spectrum = np.zeros(n_columns, dtype=np.float64)
    for _ in range(max(1, int(iterations))):
        precision = np.bincount(
            support_x, weights=weights * weights / variance, minlength=n_columns)
        right_hand = np.bincount(
            support_x, weights=weights * signal / variance, minlength=n_columns)
        spectrum = np.divide(
            right_hand, precision,
            out=np.zeros_like(right_hand), where=precision > 0)
        optical_mean = weights * np.clip(spectrum[support_x], 0.0, None)
        variance = detector + optical_mean / gain
    return spectrum


def _profile_residual(
    sample_frames_adu: np.ndarray,
    background_adu: np.ndarray,
    model: ImageModel,
    *,
    gain: float,
    maximum_frames: int,
) -> np.ndarray:
    """Median fractional profile residual, for the refinement in Step 4.

    The inference model carries no term for the optical profile being
    slightly wrong, so a static shape error in P has nowhere to go but the
    particle-charge channel, where it is read as a cosmic ray.  The residual
    is taken as a fraction of the extracted spectrum rather than in ADU
    because the error scales with the signal: it is a shape error, not an
    offset, so a raw ADU map would not transfer between frames or exposures.
    """

    profile = np.asarray(model.profile, dtype=np.float64)
    support = profile > 0.0
    background = np.asarray(background_adu, dtype=np.float64)
    stack: list[np.ndarray] = []
    for frame in np.asarray(sample_frames_adu[:maximum_frames], dtype=np.float64):
        spectrum = _plain_profile_spectrum(frame, background, model, gain=gain)
        usable = np.isfinite(spectrum) & (spectrum > 0.0)
        if not np.any(usable):
            continue
        residual = np.zeros_like(profile)
        observed = frame - background
        with np.errstate(invalid="ignore", divide="ignore"):
            residual[:, usable] = (
                observed[:, usable] - profile[:, usable] * spectrum[usable]
            ) / spectrum[usable]
        residual[~support] = 0.0
        stack.append(residual)
    if not stack:
        return np.zeros_like(profile)
    return np.median(np.stack(stack), axis=0)


def _corrected_profile(
    profile: np.ndarray,
    residual: np.ndarray,
) -> np.ndarray:
    """P' = normalize(max(0, P + rho)) on the existing support."""

    profile = np.asarray(profile, dtype=np.float64)
    support = profile > 0.0
    updated = np.clip(profile + np.asarray(residual, dtype=np.float64), 0.0, None)
    updated[~support] = 0.0
    total = updated.sum(axis=0)
    positive = total > 0.0
    updated[:, positive] /= total[positive]
    # A column whose correction annihilates the profile keeps the original.
    updated[:, ~positive] = profile[:, ~positive]
    return updated


def calibrate_image(
    dark_frames_adu: Any,
    sample_profile_frames_adu: np.ndarray,
    instrument_background_adu: np.ndarray,
    *,
    longest_exposure_light_adu: np.ndarray | None = None,
    other_dark_frames_adu: Sequence[Any] = (),
    trace_center_rows: np.ndarray | None = None,
    gain_e_per_adu: float = 0.7,
    profile_training_frames: int = 25,
    mad_to_sigma: float = 1.4826,
    saturation_adu: float = 65535.0,
    pilot_frames: int = 31,
    offset_stride: int = 8,
    variance_clip_sigma: float = 6.0,
    minimum_sigma_adu: float = 0.5,
    event_seed_sigma: float = 8.0,
    event_grow_sigma: float = 3.0,
    trace_half_width_rows: int = 20,
    trace_averaging_width_columns: int = 41,
    profile_smoothing_width_columns: int = 9,
    ridge_smoothing_width_columns: int = 101,
    ridge_smoothing_sigma_columns: float = 12.0,
    minimum_profile_snr: float = 3.0,
    full_profile_snr: float = 15.0,
    row_smoothing_sigma_rows: float = 6.0,
    minimum_row_probability: float = 1.0e-10,
    maximum_row_probability: float = 0.05,
    maximum_amplitude_components: int = 5,
    charge_ceiling_adu: float = 65000.0,
    inner_validation_fraction: float = 0.20,
    charge_prior_seed: int = 0,
) -> ImageCalibration:
    """Build a 2-D model from closed-shutter and sample training stacks.

    ``dark_frames_adu`` and ``sample_profile_frames_adu`` are closed- and
    open-shutter frames at the exposure in use.

    ``instrument_background_adu`` is the light of each pixel that does not
    grow with the exposure time, as measured by
    ``fit_instrument_background``.  Zero everywhere means that it was not
    measured; the light that falls on the detector during the readout is then
    estimated from the sample frames.

    ``longest_exposure_light_adu`` is an average image of the same sample at
    its longest exposure, less the dark image and the instrumental
    background.  It locates the rows that hold the light and gives columns
    with little light their row profile.  Without it, both come from the
    sample frames.

    ``other_dark_frames_adu`` are closed-shutter stacks at other exposures.
    Their events are pooled with those of ``dark_frames_adu`` for the size
    and the charge of events, and for how often a pixel directly beside one hit
    pixel, or beside two or more, is hit as well.

    ``trace_center_rows`` gives the center of the lit rows in each column, for
    a caller who has located it otherwise, such as with a white-light source
    and ``locate_trace``.
    """

    dark = _image_frames("dark_frames_adu", dark_frames_adu)
    sample = _validated_image_stack(
        "sample_profile_frames_adu",
        sample_profile_frames_adu,
    )
    shape = tuple(int(size) for size in dark.shape[1:])
    n_rows, n_columns = shape
    if sample.shape[1:] != shape:
        raise ValueError("dark and sample-profile images must match")
    other_dark = [
        _image_frames("other_dark_frames_adu", frames)
        for frames in other_dark_frames_adu
    ]
    if any(tuple(frames.shape[1:]) != shape for frames in other_dark):
        raise ValueError("other_dark_frames_adu must match dark_frames_adu")
    instrument_background = _detector_map(
        "instrument_background_adu", instrument_background_adu, shape
    )
    longest_light = (
        None
        if longest_exposure_light_adu is None
        else _detector_map(
            "longest_exposure_light_adu", longest_exposure_light_adu, shape
        )
    )
    gain = _positive_float("gain_e_per_adu", gain_e_per_adu)
    mad_scale = _positive_float("mad_to_sigma", mad_to_sigma)
    saturation = _positive_float("saturation_adu", saturation_adu)
    n_pilot = _positive_integer("pilot_frames", pilot_frames)
    stride = _positive_integer("offset_stride", offset_stride)
    clip_sigma = _positive_float("variance_clip_sigma", variance_clip_sigma)
    sigma_floor = _positive_float("minimum_sigma_adu", minimum_sigma_adu)
    seed_threshold = _positive_float("event_seed_sigma", event_seed_sigma)
    growth_threshold = _positive_float("event_grow_sigma", event_grow_sigma)
    if seed_threshold <= growth_threshold:
        raise ValueError("event_seed_sigma must be greater than event_grow_sigma")
    half_width = _nonnegative_integer(
        "trace_half_width_rows",
        trace_half_width_rows,
    )
    if 2 * half_width + 1 >= n_rows:
        raise ValueError(
            "trace width must leave detector rows outside the trace; use a "
            "smaller trace_half_width_rows"
        )
    trace_width = _positive_integer(
        "trace_averaging_width_columns",
        trace_averaging_width_columns,
    )
    profile_width = _positive_integer(
        "profile_smoothing_width_columns",
        profile_smoothing_width_columns,
    )
    ridge_width = _positive_integer(
        "ridge_smoothing_width_columns",
        ridge_smoothing_width_columns,
    )
    ridge_sigma = _positive_float(
        "ridge_smoothing_sigma_columns",
        ridge_smoothing_sigma_columns,
    )
    minimum_snr = _positive_float("minimum_profile_snr", minimum_profile_snr)
    full_snr = _positive_float("full_profile_snr", full_profile_snr)
    if minimum_snr >= full_snr:
        raise ValueError("minimum_profile_snr must be below full_profile_snr")
    row_sigma = _positive_float("row_smoothing_sigma_rows", row_smoothing_sigma_rows)
    probability_floor = _positive_float(
        "minimum_row_probability", minimum_row_probability)
    probability_cap = _positive_float(
        "maximum_row_probability", maximum_row_probability)
    if probability_floor >= probability_cap:
        raise ValueError(
            "minimum_row_probability must be below maximum_row_probability")
    maximum_components = _positive_integer(
        "maximum_amplitude_components",
        maximum_amplitude_components,
    )
    training_frames = _positive_integer(
        "profile_training_frames",
        profile_training_frames,
    )
    ceiling = _positive_float("charge_ceiling_adu", charge_ceiling_adu)
    inner_fraction = float(inner_validation_fraction)
    if not 0.0 < inner_fraction < 1.0:
        raise ValueError("inner_validation_fraction must lie strictly in (0, 1)")
    prior_seed = int(charge_prior_seed)
    center = None
    if trace_center_rows is not None:
        center = np.asarray(trace_center_rows, dtype=np.float64)
        if (
            center.shape != (n_columns,)
            or np.any(~np.isfinite(center))
            or np.any((center < 0) | (center > n_rows - 1))
        ):
            raise ValueError(
                "trace_center_rows must hold one detector row per column"
            )
        center = np.rint(center).astype(np.intp)

    settings = _DarkSettings(
        mad_to_sigma=mad_scale,
        pilot_frames=n_pilot,
        offset_stride=stride,
        variance_clip_sigma=clip_sigma,
        minimum_sigma_adu=sigma_floor,
        saturation_adu=saturation,
        seed_sigma=seed_threshold,
        growth_sigma=growth_threshold,
        ceiling_adu=ceiling,
    )
    own_dark = _measure_dark_stack("dark_frames_adu", dark, settings)
    dark_stacks = [
        own_dark,
        *(
            _measure_dark_stack("other_dark_frames_adu", frames, settings)
            for frames in other_dark
        ),
    ]
    for position, stack in enumerate(dark_stacks):
        size = np.repeat(stack.events.size, stack.events.size)
        lit = np.unique(stack.events.frame[size > _LARGER_THAN_A_PARTICLE])
        if lit.size:
            which = (
                "the closed-shutter stack at the exposure in use"
                if position == 0
                else f"closed-shutter stack {position} of the other exposures"
            )
            _warn_caller(
                f"more than {_LARGER_THAN_A_PARTICLE} connected bright pixels, "
                "too many for one particle and so probably light, lie in "
                f"{lit.size} of the {stack.n_frames} frames of {which}, first "
                f"in frame {lit[0]} (counted from 0). Leave such frames out: "
                "they spoil the calibration"
            )
    particle_prior, n_events, n_event_pixels = _pooled_particle_prior(
        dark_stacks,
        gain=gain,
        row_smoothing_sigma=row_sigma,
        probability_floor=probability_floor,
        probability_cap=probability_cap,
        maximum_components=maximum_components,
        inner_fraction=inner_fraction,
        random_seed=prior_seed,
    )
    if n_events < _RELIABLE_DARK_EVENTS:
        _warn_caller(
            f"the closed-shutter frames hold {n_events} particle events, the "
            f"largest of {particle_prior.maximum_event_pixels} pixels. A larger "
            f"event is left uncorrected, as about one in {n_events + 1} will "
            "be; more closed-shutter frames make that rarer"
        )
    master = own_dark.master_adu
    dark_variance = own_dark.variance_adu2

    # Step 4 of Algorithm S1.  All light in the sample frames, then the part
    # that grows with the exposure.
    all_light = _average_light(
        "sample_profile_frames_adu",
        sample,
        master,
        maximum_frames=None,
        offset_stride=stride,
    )
    readout_light_left = False
    background_measured = bool(np.any(instrument_background))
    if not background_measured:
        # whatever number of rows the caller wants to use
        instrument_background = estimate_readout_light(
            all_light, usual_half_width(n_rows)
        )
        readout_light_left = not np.any(
            instrument_background
        ) and readout_light_suspected(all_light)
    own_light = all_light - instrument_background
    rows_light = own_light if longest_light is None else longest_light
    found = locate_trace(
        rows_light,
        half_width_rows=half_width,
        averaging_width_columns=trace_width,
        smoothing_width_columns=ridge_width,
        smoothing_sigma_columns=ridge_sigma,
    )
    found_mask = trace_rows(found, n_rows, half_width)
    if longest_light is not None:
        # The offset of two stacks can differ by an ADU or two, which over all
        # rows is more than the light of a weak sample.
        rows_light = rows_light - np.median(rows_light[~found_mask])
    rows_given = center is not None
    if center is None:
        center = found
    trace_mask = trace_rows(center, n_rows, half_width)
    _check_lit_rows(
        rows_light,
        found_mask,
        trace_mask if rows_given else None,
        from_series=longest_light is not None,
        readout_light_left=readout_light_left,
    )
    diffuse = column_level(own_light, trace_mask, profile_width)
    profile, amount = measured_profile(
        own_light, trace_mask, diffuse, profile_width
    )
    weight = own_profile_weight(
        amount,
        dark_variance,
        trace_mask,
        minimum_snr=minimum_snr,
        full_snr=full_snr,
    )
    if longest_light is not None:
        longest_profile, longest_amount = measured_profile(
            longest_light,
            trace_mask,
            column_level(longest_light, trace_mask, profile_width),
            profile_width,
        )
        # Sample frames brighter than the longest exposure given have nothing
        # to borrow from it.
        if longest_amount.sum() > amount.sum():
            profile = weight * profile + (1.0 - weight) * longest_profile

    # The instrumental background is light: it is subtracted from the signal,
    # but its shot noise stays.  A single exposure gives only an estimate of it,
    # and light that the estimate leaves outside the trace counts as well.  The
    # dark image is mostly the electronic offset, which carries no shot noise.
    light_outside = instrument_background
    if not background_measured:
        light_outside = light_outside + diffuse[None, :]
    detector_variance = dark_variance + np.clip(light_outside, 0.0, None) / gain
    if background_measured:
        _check_other_light(
            diffuse,
            amount,
            detector_variance,
            trace_mask,
            gain=gain,
            minimum_snr=minimum_snr,
            full_snr=full_snr,
        )
    optical_template = np.clip(own_light - diffuse[None, :], 0.0, None) * trace_mask
    numerator = np.sum(profile * optical_template / detector_variance, axis=0)
    denominator = np.sum(profile * profile / detector_variance, axis=0)
    template_spectrum = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 0,
    )

    def model_with(row_profile: np.ndarray) -> ImageModel:
        return build_image_model(
            optical_template,
            trace_mask,
            particle_prior,
            detector_variance_adu2=detector_variance,
            spatial_profile_template=row_profile,
            template_spectrum_adu=template_spectrum,
            relative_profile_floor=0.002,
        )

    # The off-trace level of the sample is part of the profile's baseline but
    # is not subtracted from a frame, where it may be signal.
    background = master + instrument_background
    model = model_with(profile)
    profile_residual = _profile_residual(
        sample,
        background,
        model,
        gain=gain,
        maximum_frames=training_frames,
    )
    # With little light the residual is mostly noise, so it is applied in the
    # same proportion as the column's own profile.
    model = model_with(
        _corrected_profile(model.profile, profile_residual * weight[None, :])
    )
    return ImageCalibration(
        background_adu=background,
        model=model,
        dark_master_adu=master,
        dark_variance_adu2=dark_variance,
        dark_frame_offsets_adu=own_dark.offsets_adu,
        diffuse_photo_adu=diffuse,
        n_dark_events=n_events,
        n_dark_event_pixels=n_event_pixels,
        trace_center_rows=center,
    )


def _check_lit_rows(
    light: np.ndarray,
    found: np.ndarray,
    given: np.ndarray | None,
    *,
    from_series: bool,
    readout_light_left: bool,
) -> None:
    """Warn where the images do not support the rows taken to be lit.

    ``found`` marks the rows that hold most light, ``given`` those that the
    caller asked for, if any.
    """

    shown = light_outside_trace(light, found) <= 1.0
    # light that is the same on all rows does not tell them apart
    uneven = light - np.median(light[~found])
    if from_series and not shown:
        message = (
            "the frames of the longest exposure show no clearly lit rows, so "
            "events can be missed; either a pair in exposure_series is not in "
            "the order (closed_shutter, open_shutter), or the sample gives "
            "little light even at that exposure and a longer one is needed"
        )
    elif readout_light_left:
        message = (
            "the sample frames seem to hold light that was collected during "
            "the readout, but too few rows show it to tell it from the "
            "signal; the extracted spectrum can come out too high and events "
            "can be missed; frames at two or more exposures (exposure_series) "
            "tell the two apart"
        )
    elif not shown and given is None:
        message = (
            "the sample frames show no clearly lit rows, so the rows used may "
            "be the wrong ones and events can be missed; frames at two or "
            "more exposures (exposure_series) show which rows are lit"
        )
    elif (
        given is not None
        and rises_above_noise(uneven)
        and uneven[given].sum() < 0.5 * uneven[found].sum()
    ):
        message = (
            "the rows given as trace_center_rows hold less than half as much "
            "light as other rows, so events can be missed; check that they "
            "count from the first row of the images and, if they come from two "
            "exposures, that the shorter one was subtracted from the longer one"
        )
    else:
        return
    _warn_caller(message)


def _check_other_light(
    level: np.ndarray,
    amount: np.ndarray,
    variance: np.ndarray,
    trace_mask: np.ndarray,
    *,
    gain: float,
    minimum_snr: float,
    full_snr: float,
) -> None:
    """Warn of light on all rows that a measured background does not hold.

    Such light grows with the exposure.  ``level`` is its amount in a pixel,
    and ``amount`` the light of the sample, one value per column each.  The
    noise, of ``variance``, leaves it out, so that it passes for particle
    charge on the lit rows of a column with little light from the sample.
    """

    noise = np.sqrt(np.median(variance, axis=0))
    weight = own_profile_weight(
        amount,
        variance + np.clip(level, 0.0, None) / gain,
        trace_mask,
        minimum_snr=minimum_snr,
        full_snr=full_snr,
    )
    exposed = (weight < 0.5) & (level > _MUCH_OTHER_LIGHT * noise)
    if np.mean(exposed) <= 0.01:
        return
    _warn_caller(
        f"in {np.count_nonzero(exposed)} weakly lit columns the rows outside "
        f"the spectrum hold about {np.median(level[exposed]):.0f} ADU per pixel "
        "of light that grows with the exposure, such as room light; on the lit "
        "rows it can be taken for particle charge, and events in these columns "
        "can be left uncorrected; keep such light off the detector, and check "
        "that each pair in exposure_series is in the order (closed_shutter, "
        "open_shutter)"
    )


def _detector_map(
    name: str,
    values: np.ndarray,
    shape: tuple[int, int],
) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.shape != shape:
        raise ValueError(f"{name} must be a 2-D map matching the detector")
    if np.any(~np.isfinite(result)):
        raise ValueError(f"{name} must contain finite values")
    return result


def _nanmedian(values: np.ndarray, *, axis: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmedian(values, axis=axis)


def _fill_missing(
    values: np.ndarray,
    fallback: np.ndarray | None,
) -> np.ndarray:
    """Fill nonfinite columns by neighboring interpolation, then by fallback.

    The order matters.  Interpolation from the stack's own finite neighbors
    comes first, and the fallback serves only the columns interpolation
    cannot reach -- which is all of them when no column of the stack is
    usable.  A column saturated or nonfinite in every frame therefore
    inherits the local level of its neighbors rather than the pedestal of a
    different acquisition.
    """

    result = np.asarray(values, dtype=np.float64).copy()
    finite = np.isfinite(result)
    if np.any(finite):
        missing = np.flatnonzero(~finite)
        if missing.size:
            good = np.flatnonzero(finite)
            result[missing] = np.interp(missing, good, result[good])
    elif fallback is not None:
        result = np.asarray(fallback, dtype=np.float64).copy()
    if fallback is not None:
        fallback_values = np.asarray(fallback, dtype=np.float64)
        replace = ~np.isfinite(result) & np.isfinite(fallback_values)
        result[replace] = fallback_values[replace]
    if np.any(~np.isfinite(result)):
        # No usable column anywhere and no finite fallback to stand in for
        # one.  Refuse rather than return a fabricated level.
        raise ValueError("stack_adu contains no usable detector values")
    return result


def estimate_temporal_statistics(
    stack_adu: np.ndarray,
    *,
    fallback: TemporalStatistics | None = None,
    saturation_adu: float = 65535.0,
    iterations: int = 2,
    minimum_sigma_adu: float = 0.5,
) -> TemporalStatistics:
    """Estimate a robust temporal master and per-column variance.

    Per-frame common offsets are removed iteratively. A median absolute
    deviation supplies a six-sigma particle clip, after which the variance is
    the clipped second moment of all usable frames.
    """

    data = _validated_stack(stack_adu)
    saturation = _positive_float("saturation_adu", saturation_adu)
    iteration_count = _positive_integer("iterations", iterations)
    minimum_sigma = _positive_float("minimum_sigma_adu", minimum_sigma_adu)
    if fallback is not None and not isinstance(fallback, TemporalStatistics):
        raise TypeError("fallback must be TemporalStatistics or None")
    columns = data.shape[1]
    if fallback is not None and fallback.master_adu.size != columns:
        raise ValueError("fallback detector columns must match stack_adu")

    fallback_master = None if fallback is None else fallback.master_adu
    fallback_variance = None if fallback is None else fallback.variance_adu2
    valid = np.isfinite(data) & (data < saturation)
    masked = np.where(valid, data, np.nan)
    master = _fill_missing(_nanmedian(masked, axis=0), fallback_master)
    frame_offsets = np.zeros(data.shape[0], dtype=np.float64)

    for _ in range(iteration_count):
        residual = np.where(valid, data - master[None, :], np.nan)
        frame_offsets = _nanmedian(residual, axis=1)
        frame_offsets[~np.isfinite(frame_offsets)] = 0.0
        centered = np.where(valid, data - frame_offsets[:, None], np.nan)
        master = _fill_missing(_nanmedian(centered, axis=0), fallback_master)

    residual = np.where(
        valid,
        data - master[None, :] - frame_offsets[:, None],
        np.nan,
    )
    residual_location = _nanmedian(residual, axis=0)
    centered_residual = residual - residual_location[None, :]
    initial_sigma = 1.4826 * _nanmedian(np.abs(centered_residual), axis=0)
    valid_counts = np.sum(valid, axis=0).astype(np.int32)

    if fallback_variance is None:
        positive = initial_sigma[np.isfinite(initial_sigma) & (initial_sigma > 0)]
        global_sigma = float(np.median(positive)) if positive.size else minimum_sigma
        fallback_sigma = np.full(columns, global_sigma, dtype=np.float64)
    else:
        fallback_sigma = np.sqrt(fallback_variance)
    unusable = (~np.isfinite(initial_sigma)) | (initial_sigma <= 0) | (valid_counts < 3)
    initial_sigma[unusable] = fallback_sigma[unusable]
    initial_sigma = np.maximum(initial_sigma, minimum_sigma)

    inlier = valid & (np.abs(centered_residual) < 6.0 * initial_sigma[None, :])
    inlier_count = np.sum(inlier, axis=0)
    variance = np.divide(
        np.nansum(
            np.where(
                inlier,
                centered_residual * centered_residual,
                np.nan,
            ),
            axis=0,
        ),
        inlier_count,
        out=np.square(initial_sigma),
        where=inlier_count > 2,
    )
    sigma = np.sqrt(np.maximum(variance, 0.0))
    bad_sigma = (~np.isfinite(sigma)) | (sigma <= 0)
    positive_sigma = sigma[~bad_sigma]
    global_sigma = (
        float(np.median(positive_sigma)) if positive_sigma.size else minimum_sigma
    )
    sigma[bad_sigma] = global_sigma
    sigma = np.maximum(sigma, minimum_sigma)
    variance = np.square(sigma)
    return TemporalStatistics(
        master_adu=master,
        variance_adu2=variance,
        frame_offsets_adu=frame_offsets,
        valid_counts=valid_counts,
    )


def successive_difference_variance(
    stack_adu: np.ndarray,
    statistics: TemporalStatistics,
    *,
    saturation_adu: float = 65535.0,
) -> np.ndarray:
    """Noise variance of one spectrum, from differences of successive spectra.

    Half the mean squared difference between each spectrum and the next, after
    the common offsets are removed. Slow changes of the sample hardly enter it.
    Differences more than five robust standard deviations from their median,
    as left by particle events, are left out.
    """

    data = _validated_stack(stack_adu)
    valid = np.isfinite(data) & (data < _positive_float("saturation_adu", saturation_adu))
    centered = np.where(valid, data, statistics.master_adu[None, :])
    centered = centered - statistics.frame_offsets_adu[:, None]
    step = np.diff(centered, axis=0)
    step = step - np.median(step, axis=0)
    scale = np.maximum(1.4826 * np.median(np.abs(step), axis=0), 1e-12)
    kept = np.abs(step) <= 5.0 * scale
    total = np.sum(np.where(kept, step * step, 0.0), axis=0)
    return total / np.maximum(np.sum(kept, axis=0) - 1, 1) / 2.0


def _true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.r_[False, np.asarray(mask, dtype=bool), False].astype(np.int8)
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    stops = np.flatnonzero(changes == -1) - 1
    return [(int(start), int(stop)) for start, stop in zip(starts, stops, strict=True)]


def _dark_events(
    stack_adu: np.ndarray,
    temporal: TemporalStatistics,
    *,
    saturation_adu: float,
    seed_sigma: float,
    growth_sigma: float,
) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(stack_adu) & (stack_adu < saturation_adu)
    residual = (
        stack_adu - temporal.master_adu[None, :] - temporal.frame_offsets_adu[:, None]
    )
    standardized = residual / np.sqrt(temporal.variance_adu2)[None, :]
    standardized[~valid] = -np.inf
    charge_samples: list[float] = []
    widths: list[int] = []
    for frame in range(stack_adu.shape[0]):
        seed = standardized[frame] >= seed_sigma
        growth = standardized[frame] >= growth_sigma
        for start, stop in _true_runs(growth):
            if not np.any(seed[start : stop + 1]):
                continue
            event_charge = np.clip(residual[frame, start : stop + 1], 0.0, None)
            charge_samples.extend(event_charge.tolist())
            widths.append(stop - start + 1)
    return (
        np.asarray(charge_samples, dtype=np.float64),
        np.asarray(widths, dtype=np.int32),
    )


_PILOT_ROW_BLOCK = 8
_EVENT_FRAME_BATCH = 50
_MAD_TO_SIGMA = 1.4826
# Each pixel's noise scale is measured from its own pilot frames alone.  With
# fewer of them the scale is often too small, and read noise then passes the
# seed threshold as a particle event of one or two columns.  On pure noise
# that began below 300 frames and was a few events per frame at 30.
_RELIABLE_PILOT_FRAMES = 300
# The noise measured between successive reference spectra: with few of them it
# scatters widely from column to column.
_RELIABLE_REFERENCE_SPECTRA = 50


def _image_event_scale(
    frames_adu: Any,
    *,
    pilot_frames: int,
    minimum_sigma_adu: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Per-pixel dark level and noise scale from evenly spaced pilot frames.

    The stack is read a few detector rows at a time, so a stack kept on disk
    is never loaded whole.  Single precision holds detector counts exactly.
    A value that is not finite is left out of its pixel's statistics; a pixel
    with no finite value has no dark level and comes back ``nan``.

    The third value is the fewest pilot values any pixel with a dark level was
    measured from: the number of pilot frames, or less where values are not
    finite.
    """

    n_frames, n_rows, n_columns = frames_adu.shape
    take = np.linspace(0, n_frames - 1, min(pilot_frames, n_frames)).astype(int)
    master = np.empty((n_rows, n_columns), dtype=np.float32)
    sigma = np.empty((n_rows, n_columns), dtype=np.float32)
    fewest = int(take.size)
    for start in range(0, n_rows, _PILOT_ROW_BLOCK):
        stop = min(start + _PILOT_ROW_BLOCK, n_rows)
        block = np.asarray(frames_adu[take, start:stop, :], dtype=np.float32)
        finite = np.isfinite(block)
        if finite.all():
            centre = np.median(block, axis=0)
            spread = np.median(np.abs(block - centre[None]), axis=0)
        else:
            values = finite.sum(axis=0)
            measured = values > 0
            block = np.where(finite, block, np.nan)
            # A pixel with no finite value is given zeros to take a median
            # of, then marked, so that no all-nan slice reaches the median.
            block[:, ~measured] = 0.0
            centre = np.nanmedian(block, axis=0)
            spread = np.nanmedian(np.abs(block - centre[None]), axis=0)
            centre[~measured] = np.nan
            spread[~measured] = np.nan
            if measured.any():
                fewest = min(fewest, int(values[measured].min()))
        master[start:stop] = centre
        sigma[start:stop] = np.maximum(_MAD_TO_SIGMA * spread, minimum_sigma_adu)
    return master, sigma, fewest


def _projected_stack_events(
    frames_adu: Any,
    *,
    saturation_adu: float,
    seed_sigma: float,
    growth_sigma: float,
    minimum_sigma_adu: float,
    pilot_frames: int,
) -> tuple[list[tuple[int, int, np.ndarray]], int]:
    """Frame index, first column and per-column charge of each usable event.

    An event is a connected group of pixels above ``growth_sigma`` that holds
    at least one pixel above ``seed_sigma``; diagonal neighbors connect.  Its
    charge above the dark level is summed down the rows, which is what full
    vertical binning does before readout.  An event is dropped if it reaches
    the detector edge or if the rectangle it spans holds a saturated pixel:
    its charge is not fully measured.  A pixel that is not finite, or that
    has no dark level, counts as saturated.

    Returned with the events is the fewest pilot values a pixel's noise scale
    was measured from.
    """

    master, sigma, scale_values = _image_event_scale(
        frames_adu,
        pilot_frames=pilot_frames,
        minimum_sigma_adu=minimum_sigma_adu,
    )
    unmeasured = ~np.isfinite(master)
    if unmeasured.any():
        # keep the arithmetic below free of nan; these pixels are masked
        master = np.where(unmeasured, np.float32(0.0), master)
        sigma = np.where(unmeasured, np.float32(1.0), sigma)
    else:
        unmeasured = None
    n_frames, n_rows, n_columns = frames_adu.shape
    connectivity = np.ones((3, 3), dtype=bool)
    events: list[tuple[int, int, np.ndarray]] = []
    for start in range(0, n_frames, _EVENT_FRAME_BATCH):
        batch = np.asarray(
            frames_adu[start : start + _EVENT_FRAME_BATCH],
            dtype=np.float32,
        )
        for offset, frame in enumerate(batch):
            saturated = ~np.isfinite(frame) | (frame >= saturation_adu)
            if unmeasured is not None:
                saturated |= unmeasured
            residual = frame - master
            standardized = residual / sigma
            seed = ~saturated & (standardized >= seed_sigma)
            if not np.any(seed):
                continue
            labels, _ = ndi.label(
                ~saturated & (standardized >= growth_sigma),
                connectivity,
            )
            boxes = ndi.find_objects(labels)
            for label in np.unique(labels[seed]):
                rows, columns = boxes[int(label) - 1]
                member = labels[rows, columns] == label
                at_edge = (
                    rows.start == 0
                    or rows.stop == n_rows
                    or columns.start == 0
                    or columns.stop == n_columns
                )
                if at_edge or np.any(saturated[rows, columns]):
                    continue
                charge = np.where(member, residual[rows, columns], 0.0).sum(
                    axis=0,
                    dtype=np.float64,
                )
                events.append((start + offset, int(columns.start), charge))
    return events, scale_values


def project_image_events(
    *dark_frames_adu: Any,
    saturation_adu: float = 65535.0,
    seed_sigma: float = 8.0,
    growth_sigma: float = 3.0,
    minimum_sigma_adu: float = 0.5,
    pilot_frames: int = 300,
) -> ProjectedEvents:
    """Measure particle events in image-mode dark stacks, summed down the rows.

    Each stack has shape ``(frames, detector rows, detector columns)``.  It
    may be a NumPy array or anything indexed the same way, such as a Zarr or
    HDF5 dataset, which is then read a few frames at a time.  The frames must
    cover the detector rows that the row-summed readout sums, at the same
    gain.

    Stacks may differ in exposure: a particle deposits its charge at once, so
    the charge it leaves does not depend on the exposure time.  Each stack is
    given its own dark level and noise scale, and the events of every stack
    are pooled in the order the stacks are given.

    The noise scale of each pixel comes from up to ``pilot_frames`` frames of
    its stack.  Give each stack at least 300 frames and leave ``pilot_frames``
    at 300 or more: with fewer, read noise can be taken for small particle
    events, and a warning says so.  Values that are not finite count as
    missing frames at their pixel, so a stack that was only partly written
    draws the same warning.
    """

    if not dark_frames_adu:
        raise ValueError("at least one image-mode dark stack is required")
    saturation = _positive_float("saturation_adu", saturation_adu)
    seed_threshold = _positive_float("seed_sigma", seed_sigma)
    growth_threshold = _positive_float("growth_sigma", growth_sigma)
    if seed_threshold <= growth_threshold:
        raise ValueError("seed_sigma must be greater than growth_sigma")
    minimum_sigma = _positive_float("minimum_sigma_adu", minimum_sigma_adu)
    pilot = _positive_integer("pilot_frames", pilot_frames)
    charges: list[np.ndarray] = []
    widths: list[int] = []
    fewest_scale_frames = _RELIABLE_PILOT_FRAMES
    short_stack = thin_pixels = False
    for frames in dark_frames_adu:
        if not hasattr(frames, "shape") or not hasattr(frames, "dtype"):
            frames = np.asarray(frames)
        shape = tuple(frames.shape)
        if len(shape) != 3 or shape[0] < 3 or min(shape[1:]) < 3:
            raise ValueError(
                "each image-mode dark stack must have shape (at least three "
                "frames, detector rows, detector columns); reshape a "
                "(frame, row) table to three dimensions first"
            )
        if np.dtype(frames.dtype).kind not in "uif":
            raise ValueError("image-mode dark stacks must contain numeric values")
        events, scale_values = _projected_stack_events(
            frames,
            saturation_adu=saturation,
            seed_sigma=seed_threshold,
            growth_sigma=growth_threshold,
            minimum_sigma_adu=minimum_sigma,
            pilot_frames=pilot,
        )
        fewest_scale_frames = min(fewest_scale_frames, scale_values)
        short_stack = short_stack or int(shape[0]) < _RELIABLE_PILOT_FRAMES
        # missing values are a cause only where they leave too few frames
        thin_pixels = thin_pixels or scale_values < min(
            pilot, int(shape[0]), _RELIABLE_PILOT_FRAMES
        )
        for _, _, charge in events:
            charges.append(charge)
            widths.append(charge.size)
    if not widths:
        raise ValueError("image-mode dark stacks contain no usable particle events")
    if fewest_scale_frames < _RELIABLE_PILOT_FRAMES:
        # what to do about it depends on what left so few frames
        remedies = []
        if short_stack:
            remedies.append(
                f"Use at least {_RELIABLE_PILOT_FRAMES} dark frames per stack"
            )
        if pilot < _RELIABLE_PILOT_FRAMES:
            remedies.append(
                f"Leave pilot_frames at {_RELIABLE_PILOT_FRAMES} or more"
            )
        if thin_pixels:
            remedies.append(
                "At some pixels the other frames hold values that are not finite"
            )
        _warn_caller(
            f"the noise scale of an image-mode dark stack rests on "
            f"{fewest_scale_frames} frame"
            f"{'' if fewest_scale_frames == 1 else 's'}; below "
            f"{_RELIABLE_PILOT_FRAMES}, read noise can be taken for small "
            "particle events. "
            + ". ".join(remedies)
        )
    return ProjectedEvents(
        column_charges_adu=np.concatenate(charges),
        event_widths=np.asarray(widths, dtype=np.int64),
    )


def _event_rate_from_counts(
    exposure_ms: np.ndarray,
    n_events: np.ndarray,
    n_frames: np.ndarray,
    detector_columns: int | None = None,
) -> EventRate:
    """Nonnegative line through the events per frame observed at each exposure.

    Each exposure is weighted by the square root of its frame count.  With a
    single exposure a slope cannot be identified, so the line is the measured
    rate, good at that exposure only.  The floor is half an event in all the
    frames together.
    """

    order = np.argsort(exposure_ms)
    seconds = np.asarray(exposure_ms, dtype=np.float64)[order] / 1000.0
    frames = np.asarray(n_frames, dtype=np.float64)[order]
    observed = np.asarray(n_events, dtype=np.float64)[order] / frames
    if seconds.size == 1:
        intercept, slope = float(observed[0]), 0.0
    else:
        weights = np.sqrt(frames)
        design = np.column_stack([np.ones_like(seconds), seconds])
        coefficients, _ = nnls(design * weights[:, None], observed * weights)
        intercept, slope = float(coefficients[0]), float(coefficients[1])
    return EventRate(
        intercept_events_per_frame=intercept,
        slope_events_per_frame_per_second=slope,
        floor_events_per_frame=0.5 / (float(frames.sum()) + 1.0),
        detector_columns=detector_columns,
    )


def _exposure_key_ms(value: Any) -> float:
    """An exposure given as a mapping key, in milliseconds."""

    if isinstance(value, bool | np.bool_ | str | bytes):
        raise TypeError("each exposure must be a number, in milliseconds")
    try:
        return _positive_float("exposure_ms", value)
    except TypeError:
        raise TypeError("each exposure must be a number, in milliseconds") from None


def fit_instrument_background(
    exposure_series: Mapping[float, tuple[Any, Any]],
    *,
    open_frames: int = 51,
    closed_frames: int = 31,
    saturation_adu: float = 65535.0,
) -> np.ndarray:
    """Measure the light of each pixel that does not grow with the exposure.

    The mapping takes an exposure in milliseconds to a pair of stacks,
    ``(closed_shutter, open_shutter)``, each of shape
    ``(frames, detector rows, detector columns)``.  Sample signal grows with
    exposure time and the instrumental background B^inst does not, so a line
    is fitted to each pixel's open-minus-closed level against exposure and
    its intercept is returned, in ADU.

    Each exposure is weighted by the inverse square of its exposure time: the
    light of a sample changes a little from one acquisition to the next, and
    such a change matters least at short exposures.  An exposure at which a
    pixel is nearly saturated is left out for that pixel.  Medians over a few
    evenly spaced frames keep particle events out.  A stack may be an array or
    an array-like store that is indexed by frame.
    """

    background, _ = _fit_exposure_series(
        exposure_series,
        open_frames=open_frames,
        closed_frames=closed_frames,
        saturation_adu=saturation_adu,
    )
    return background


def _fit_exposure_series(
    exposure_series: Mapping[float, tuple[Any, Any]],
    *,
    open_frames: int = 51,
    closed_frames: int = 31,
    offset_stride: int = 8,
    saturation_adu: float = 65535.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Instrumental background, and the other light at the longest exposure."""

    if not isinstance(exposure_series, Mapping):
        raise TypeError(
            "exposure_series must map an exposure in milliseconds to a "
            "(closed_shutter, open_shutter) pair of image stacks"
        )
    if len(exposure_series) < 2:
        raise ValueError(
            "exposure_series needs image stacks at two or more exposures; "
            "with one, leave it out"
        )
    n_open = _positive_integer("open_frames", open_frames)
    n_closed = _positive_integer("closed_frames", closed_frames)
    limit = _nearly_saturated_adu(_positive_float("saturation_adu", saturation_adu))
    exposures: list[float] = []
    levels: list[np.ndarray] = []
    below_limit: list[np.ndarray] = []
    dark_below_limit: list[np.ndarray] = []
    for exposure_ms, pair in exposure_series.items():
        exposure = _exposure_key_ms(exposure_ms)
        if exposure in exposures:
            raise ValueError("each exposure may be given only once")
        if not isinstance(pair, tuple | list) or len(pair) != 2:
            raise TypeError(
                "each exposure needs a (closed_shutter, open_shutter) pair"
            )
        closed = _image_frames("closed_shutter", pair[0])
        opened = _image_frames("open_shutter", pair[1])
        shape = tuple(closed.shape[1:])
        if shape != tuple(opened.shape[1:]) or (
            levels and levels[0].shape != shape
        ):
            raise ValueError(
                "every image stack in exposure_series must have the same "
                "detector rows and columns"
            )
        dark, _ = _master_dark(
            "closed_shutter",
            closed,
            pilot_frames=max(3, n_closed),
            offset_stride=offset_stride,
        )
        exposures.append(exposure)
        levels.append(
            _average_light(
                "open_shutter",
                opened,
                dark,
                maximum_frames=n_open,
                offset_stride=offset_stride,
            )
        )
        below_limit.append(levels[-1] + dark < limit)
        dark_below_limit.append(dark < limit)
    time = np.asarray(exposures, dtype=np.float64)[:, None, None] / min(exposures)
    level = np.stack(levels)
    usable = np.stack(below_limit)
    # A line needs two exposures.  A pixel without them keeps all of them; one
    # that is saturated in the dark as well is defective and not worth a word.
    unknown = np.count_nonzero(usable, axis=0) < 2
    usable |= unknown
    n_unknown = int(np.count_nonzero(unknown & np.any(dark_below_limit, axis=0)))
    if n_unknown:
        _warn_caller(
            f"{n_unknown} pixels are nearly saturated at all but one of the "
            "exposures in exposure_series, so the light that does not grow "
            "with the exposure is not known there and their signal can come "
            "out too low; add a shorter exposure"
        )
    weight = usable / time**2
    sum_w = weight.sum(axis=0)
    sum_t = (weight * time).sum(axis=0)
    sum_tt = np.count_nonzero(usable, axis=0)
    share = weight * (sum_tt - time * sum_t) / (sum_w * sum_tt - sum_t**2)
    background = np.sum(share * level, axis=0)
    return background, level[int(np.argmax(time))] - background


def fit_event_rate(
    dark_frames_by_exposure_ms: Mapping[float, np.ndarray],
    *,
    saturation_adu: float = 65535.0,
    temporal_iterations: int = 2,
    minimum_sigma_adu: float = 0.5,
    seed_sigma: float = 8.0,
    growth_sigma: float = 3.0,
) -> EventRate:
    """Fit the particle event rate across exposures from row-summed dark stacks.

    The mapping takes an exposure in milliseconds to a closed-shutter stack
    of shape ``(frames, detector columns)``.  Events are counted in each stack
    as ``calibrate_spectrum_dark`` counts them, and a nonnegative line is
    fitted to the events per frame against the exposure time.

    A line needs stacks at two or more exposures, all of the same detector
    columns.  With dark frames at one exposure only, leave ``event_rate`` out
    of the calibration, which then measures the rate in its own dark stack.
    """

    if not isinstance(dark_frames_by_exposure_ms, Mapping):
        raise TypeError(
            "dark_frames_by_exposure_ms must map an exposure in milliseconds "
            "to a row-summed dark stack"
        )
    if len(dark_frames_by_exposure_ms) < 2:
        raise ValueError(
            "a line across exposures needs row-summed dark stacks at two or "
            "more exposures; with one, leave event_rate out and the "
            "calibration measures the rate in its own dark stack"
        )
    saturation = _positive_float("saturation_adu", saturation_adu)
    seed_threshold = _positive_float("seed_sigma", seed_sigma)
    growth_threshold = _positive_float("growth_sigma", growth_sigma)
    if seed_threshold <= growth_threshold:
        raise ValueError("seed_sigma must be greater than growth_sigma")
    exposures: list[float] = []
    n_events: list[int] = []
    n_frames: list[int] = []
    detector_columns: int | None = None
    for exposure_ms, stack_adu in dark_frames_by_exposure_ms.items():
        exposure = _exposure_key_ms(exposure_ms)
        if exposure in exposures:
            raise ValueError("each exposure may be given only once")
        data = _validated_stack(stack_adu)
        if detector_columns is None:
            detector_columns = int(data.shape[1])
        elif int(data.shape[1]) != detector_columns:
            raise ValueError(
                "every row-summed dark stack must have the same number of "
                "detector columns: a wider frame catches more events"
            )
        temporal = estimate_temporal_statistics(
            data,
            saturation_adu=saturation,
            iterations=temporal_iterations,
            minimum_sigma_adu=minimum_sigma_adu,
        )
        _, widths = _dark_events(
            data,
            temporal,
            saturation_adu=saturation,
            seed_sigma=seed_threshold,
            growth_sigma=growth_threshold,
        )
        exposures.append(exposure)
        n_events.append(int(widths.size))
        n_frames.append(int(data.shape[0]))
    return _event_rate_from_counts(
        np.asarray(exposures),
        np.asarray(n_events),
        np.asarray(n_frames),
        detector_columns,
    )


def calibrate_spectrum_dark(
    stack_adu: np.ndarray,
    *,
    exposure_ms: float,
    saturation_adu: float = 65535.0,
    temporal_iterations: int = 2,
    minimum_sigma_adu: float = 0.5,
    seed_sigma: float = 8.0,
    growth_sigma: float = 3.0,
    maximum_samples: int = 4000,
    seed: int = 20260819,
    particle_events: ProjectedEvents | None = None,
    event_rate: EventRate | None = None,
) -> SpectrumDarkCalibration:
    """Calibrate one row-summed exposure from raw closed-shutter frames.

    The stack gives each column's dark level and variance.  The particle
    charges and widths come from ``particle_events``, measured in image-mode
    dark frames by ``project_image_events``.  The event rate comes from
    ``event_rate``, fitted across exposures by ``fit_event_rate``; without it
    the rate is the one measured in this stack, held above the same floor.

    Without ``particle_events`` the charges are those of the events found in
    this stack alone.  A row-summed stack holds few events, so that list is
    short and leaves a large event poorly matched; a warning says so.
    """

    data = _validated_stack(stack_adu)
    exposure = _positive_float("exposure_ms", exposure_ms)
    saturation = _positive_float("saturation_adu", saturation_adu)
    seed_threshold = _positive_float("seed_sigma", seed_sigma)
    growth_threshold = _positive_float("growth_sigma", growth_sigma)
    if seed_threshold <= growth_threshold:
        raise ValueError("seed_sigma must be greater than growth_sigma")
    if particle_events is not None and not isinstance(particle_events, ProjectedEvents):
        raise TypeError("particle_events must be ProjectedEvents")
    if event_rate is not None and not isinstance(event_rate, EventRate):
        raise TypeError("event_rate must be EventRate")
    n_columns = int(data.shape[1])
    if (
        event_rate is not None
        and event_rate.detector_columns is not None
        and event_rate.detector_columns != n_columns
    ):
        raise ValueError(
            f"event_rate was fitted on stacks of {event_rate.detector_columns} "
            f"detector columns and this stack has {n_columns}; a rate in "
            "events per frame holds for one detector width"
        )
    if particle_events is not None:
        too_wide = int(np.count_nonzero(particle_events.event_widths > n_columns))
        if too_wide:
            raise ValueError(
                f"particle_events holds events wider than the {n_columns} "
                f"detector columns of this stack ({too_wide} of "
                f"{particle_events.n_events}); measure the events in "
                "image-mode frames of the same detector columns"
            )
    temporal = estimate_temporal_statistics(
        data,
        saturation_adu=saturation,
        iterations=temporal_iterations,
        minimum_sigma_adu=minimum_sigma_adu,
    )
    charge_samples, widths = _dark_events(
        data,
        temporal,
        saturation_adu=saturation,
        seed_sigma=seed_threshold,
        growth_sigma=growth_threshold,
    )
    n_frames = int(data.shape[0])
    if event_rate is not None:
        events_per_frame = event_rate.events_per_frame(exposure)
    elif particle_events is not None:
        events_per_frame = _event_rate_from_counts(
            np.asarray([exposure]),
            np.asarray([widths.size]),
            np.asarray([n_frames]),
        ).events_per_frame(exposure)
    else:
        events_per_frame = widths.size / n_frames
    if particle_events is not None:
        charge_samples = particle_events.column_charges_adu
        widths = particle_events.event_widths
    elif widths.size == 0:
        raise ValueError(
            "closed-shutter stack contains no detected particle events; "
            "pass particle_events measured in image-mode dark frames"
        )
    else:
        _warn_caller(
            f"the particle charge list holds {charge_samples.size} charges "
            f"from the {widths.size} events found in the row-summed dark "
            "frames; the published method measures it in image-mode dark "
            "frames (pass particle_events=project_image_events(...))"
        )
    particle = build_spectrum_calibration(
        charge_samples,
        widths,
        events_per_frame=events_per_frame,
        detector_columns=data.shape[1],
        exposure_ms=exposure,
        maximum_samples=maximum_samples,
        seed=seed,
    )
    return SpectrumDarkCalibration(
        temporal=temporal,
        particle_calibration=particle,
    )


def calibrate_spectrum_reference(
    stack_adu: np.ndarray,
    dark: SpectrumDarkCalibration,
    *,
    saturation_adu: float = 65535.0,
    temporal_iterations: int = 2,
    minimum_sigma_adu: float = 0.5,
) -> TemporalStatistics:
    """Measure the noise of a spectrum in open-shutter spectra of a sample.

    ``SpectrumCalibrator`` calculates the noise and does not need this.  It
    serves to check the detector gain: at each column, the calculated noise
    should agree with the one measured here.

    The variance is that of one spectrum, from differences of successive
    spectra, and never below the dark variance.  The stack therefore holds
    single spectra, not averages, in the order they were recorded.  About 100
    spectra are enough; a warning says so when there are fewer than 50.
    """

    if not isinstance(dark, SpectrumDarkCalibration):
        raise TypeError("dark must be SpectrumDarkCalibration")
    reference = estimate_temporal_statistics(
        stack_adu,
        fallback=dark.temporal,
        saturation_adu=saturation_adu,
        iterations=temporal_iterations,
        minimum_sigma_adu=minimum_sigma_adu,
    )
    n_spectra = int(reference.frame_offsets_adu.size)
    if n_spectra < _RELIABLE_REFERENCE_SPECTRA:
        _warn_caller(
            f"the noise of a spectrum rests on {n_spectra} reference spectra; "
            f"below {_RELIABLE_REFERENCE_SPECTRA} it is uncertain. About 100 "
            "single spectra in the order they were recorded are enough"
        )
    return TemporalStatistics(
        master_adu=reference.master_adu,
        variance_adu2=np.maximum(
            successive_difference_variance(
                stack_adu, reference, saturation_adu=saturation_adu
            ),
            dark.variance_adu2,
        ),
        frame_offsets_adu=reference.frame_offsets_adu,
        valid_counts=reference.valid_counts,
    )
