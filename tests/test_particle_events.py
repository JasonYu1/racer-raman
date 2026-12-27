"""Checks on the particle events and event rate behind the row-summed calibration.

Runnable directly (``python tests/test_particle_events.py``) so it needs
nothing beyond the package's own dependencies; the ``test_`` names also let
pytest collect it if that is ever added.

The published row-summed method takes its particle charges from events
measured in image-mode dark frames and summed down the detector rows, and its
event rate from a nonnegative line fitted across exposures.  ``_record_events``
and ``_record_rate`` restate those two steps, written here independently of
the package, and the package is held to them.

A row-summed dark stack holds few events, so a charge list built from it alone
is short and leaves a large event poorly matched.  The last test plants such
an event and checks that the image-mode charges are what correct it.
"""
from __future__ import annotations

import inspect
import re
import subprocess
import sys
import traceback
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from racer_raman import (  # noqa: E402
    EventRate,
    ProjectedEvents,
    SpectrumCalibrator,
    build_spectrum_calibration,
    calibrate_spectrum_dark,
    fit_event_rate,
    project_image_events,
)
from racer_raman import calibration as cal  # noqa: E402

SATURATION = 65535.0
GAIN = 4.0
ROWS, COLUMNS, FRAMES = 24, 40, 40
PEDESTAL = 600.0

# The fixtures are short so that they run quickly, and their noise is bounded
# so that none of it can pass as an event.  The warning that a short stack
# earns is checked in its own test and silenced everywhere else.
SHORT_STACK = "the noise scale of an image-mode dark stack"
warnings.filterwarnings("ignore", message=SHORT_STACK)
# no arithmetic in the package may leak a numerical warning
warnings.simplefilter("error", RuntimeWarning)

# above the growth threshold of a pixel but below its seed threshold
FAINT = 8.0
# frame -> pixels (row, column, charge) planted on top of the dark level
PLANTED = {
    5: [(8, 10, 400.0), (8, 11, 300.0), (9, 10, 200.0), (9, 11, 100.0),  # 2 x 2
        (15, 30, 500.0)],                                # a second event
    9: [(5, 20, 250.0), (6, 21, 250.0), (7, 22, 250.0)],  # diagonal chain
    12: [(10, 0, 400.0), (10, 1, 400.0)],                # at the left edge
    14: [(ROWS - 1, 15, 400.0)],                         # at the bottom edge
    20: [(12, 24, 5000.0), (11, 25, 5000.0), (12, 26, 5000.0),  # saturated core
         (4, 5, 300.0)],                                 # elsewhere, kept
    25: [(18, 33, 400.0), (18, 34, FAINT),               # core and a faint wing
         (3, 12, FAINT)],                                # faint alone: no event
    30: [(20, column, 300.0) for column in range(5, 10)],  # five columns wide
}
SATURATED = {20: [(12, 25)]}
# what should come out, in frame order: (width, charge per column)
EXPECTED = [
    (2, [600.0, 400.0]),
    (1, [500.0]),
    (3, [250.0, 250.0, 250.0]),
    (1, [300.0]),
    (2, [400.0, FAINT]),
    (5, [300.0] * 5),
]


def _dark_image_stack(
    seed: int = 7,
    *,
    frames: int = FRAMES,
    rows: int = ROWS,
    columns: int = COLUMNS,
    pedestal: float = PEDESTAL,
    planted: dict | None = None,
    saturated: dict | None = None,
) -> np.ndarray:
    """Whole-number dark frames whose noise never reaches the growth threshold."""

    rng = np.random.default_rng(seed)
    stack = pedestal + rng.integers(-2, 3, (frames, rows, columns)).astype(float)
    for frame, pixels in (PLANTED if planted is None else planted).items():
        for row, column, charge in pixels:
            stack[frame, row, column] += charge
    for frame, pixels in (SATURATED if saturated is None else saturated).items():
        for row, column in pixels:
            stack[frame, row, column] = SATURATION
    return stack


def _record_events(
    stack: np.ndarray,
    *,
    seed_sigma: float = 8.0,
    growth_sigma: float = 3.0,
    minimum_sigma: float = 0.5,
    pilot_frames: int = 300,
) -> tuple[np.ndarray, np.ndarray]:
    """Projected events as the method of record measures them."""

    n_frames = stack.shape[0]
    take = np.linspace(0, n_frames - 1, min(pilot_frames, n_frames)).astype(int)
    pilot = stack[take].astype(np.float32)
    master = np.median(pilot, axis=0)
    sigma = np.maximum(
        1.4826 * np.median(np.abs(pilot - master[None]), axis=0), minimum_sigma)
    eight = np.ones((3, 3), dtype=bool)
    charges, widths = [], []
    for frame in stack.astype(np.float32):
        saturated = ~np.isfinite(frame) | (frame >= SATURATION)
        residual = frame - master
        z = residual / sigma
        labels, count = ndi.label(~saturated & (z >= growth_sigma), eight)
        for value in range(1, count + 1):
            rows, cols = np.nonzero(labels == value)
            if not np.any(z[rows, cols] >= seed_sigma):
                continue
            if (rows.min() == 0 or rows.max() == frame.shape[0] - 1
                    or cols.min() == 0 or cols.max() == frame.shape[1] - 1):
                continue
            if saturated[rows.min():rows.max() + 1,
                         cols.min():cols.max() + 1].any():
                continue
            projected = np.zeros(cols.max() - cols.min() + 1)
            np.add.at(projected, cols - cols.min(),
                      residual[rows, cols].astype(float))
            charges.append(projected)
            widths.append(projected.size)
    return np.concatenate(charges), np.asarray(widths)


def _record_rate(exposure_ms, n_events, n_frames) -> tuple[float, float, float]:
    """Intercept, slope and floor of the rate line, without a solver.

    The constrained fit is the unconstrained weighted fit when that is
    nonnegative, and otherwise the better of the two one-parameter fits.
    """

    seconds = np.asarray(exposure_ms, float) / 1000.0
    frames = np.asarray(n_frames, float)
    rate = np.asarray(n_events, float) / frames
    floor = 0.5 / (frames.sum() + 1.0)
    if seconds.size == 1:
        return float(rate[0]), 0.0, floor
    design = np.column_stack([np.ones_like(seconds), seconds])
    solution = np.linalg.lstsq(design * np.sqrt(frames)[:, None],
                               rate * np.sqrt(frames), rcond=None)[0]
    if np.all(solution >= 0.0):
        return float(solution[0]), float(solution[1]), floor
    slope = float(np.sum(frames * seconds * rate) / np.sum(frames * seconds**2))
    level = float(np.sum(frames * rate) / np.sum(frames))
    cost_slope = np.sum(frames * (rate - slope * seconds) ** 2)
    cost_level = np.sum(frames * (rate - level) ** 2)
    if cost_slope <= cost_level:
        return 0.0, max(slope, 0.0), floor
    return max(level, 0.0), 0.0, floor


def _raises(error, call, *args, **kwargs) -> str:
    try:
        call(*args, **kwargs)
    except error as caught:
        return str(caught)
    raise AssertionError("%s was not raised" % error.__name__)


# --- events measured in image-mode dark frames -----------------------------
def test_projected_events_are_those_of_the_method_of_record() -> None:
    stack = _dark_image_stack()
    events = project_image_events(stack)
    charges, widths = _record_events(stack)
    assert np.array_equal(events.event_widths, widths)
    assert np.array_equal(events.column_charges_adu, charges)

    # with other thresholds and a thinner pilot, still the same events
    events = project_image_events(stack, seed_sigma=6.0, growth_sigma=2.0,
                                  pilot_frames=11)
    charges, widths = _record_events(stack, seed_sigma=6.0, growth_sigma=2.0,
                                     pilot_frames=11)
    assert np.array_equal(events.event_widths, widths)
    assert np.array_equal(events.column_charges_adu, charges)


def test_detector_rows_beyond_the_last_full_block_are_measured_too() -> None:
    """The dark level is read eight rows at a time; 21 rows leave five over."""

    rows = 21
    assert rows % cal._PILOT_ROW_BLOCK != 0
    planted = {
        6: [(3, 10, 400.0)],                       # in the first block
        11: [(18, 20, 500.0), (19, 21, 300.0)],    # in the rows left over
    }
    stack = _dark_image_stack(rows=rows, pedestal=3000.0, planted=planted,
                              saturated={})
    master, sigma, values = cal._image_event_scale(
        stack, pilot_frames=300, minimum_sigma_adu=0.5)
    assert master.shape == sigma.shape == (rows, COLUMNS)
    assert values == FRAMES
    # a row that was never filled would not hold the dark level
    assert np.all(np.abs(master - 3000.0) <= 2.0)
    assert np.all((sigma >= 0.5) & (sigma < 5.0))
    events = project_image_events(stack)
    charges, widths = _record_events(stack)
    assert events.event_widths.tolist() == widths.tolist() == [1, 2]
    assert np.array_equal(events.column_charges_adu, charges)


def test_a_short_stack_warns_that_noise_passes_as_events() -> None:
    def warned(*stacks, **keywords) -> list:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            project_image_events(*stacks, **keywords)
        return [item for item in caught if SHORT_STACK in str(item.message)]

    def said(*stacks, **keywords) -> str:
        found = warned(*stacks, **keywords)
        assert len(found) == 1, len(found)
        return str(found[0].message)

    short = _dark_image_stack()                      # 40 frames
    full = _dark_image_stack(frames=300)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        line = inspect.currentframe().f_lineno + 1
        project_image_events(short)
    assert len(caught) == 1 and issubclass(caught[0].category, UserWarning)
    assert str(caught[0].message).startswith(SHORT_STACK + " rests on 40 frames")
    # the warning names the line that called the package, not the package
    assert Path(caught[0].filename).name == Path(__file__).name
    assert caught[0].lineno == line
    assert not warned(full)
    assert not warned(_dark_image_stack(frames=320))
    # a thin pilot is as short as a short stack
    assert "rests on 11 frames" in said(full, pilot_frames=11)
    assert "rests on 299 frames" in said(full, pilot_frames=299)
    # one warning for the shortest of the stacks, wherever it stands
    shortest = _dark_image_stack(seed=3, frames=31)
    for stacks in ((full, short, shortest), (shortest, short, full),
                   (short, shortest, full)):
        assert "rests on 31 frames" in said(*stacks)

    # what to do about it depends on what left so few frames
    more_frames, more_pilot = "dark frames per stack", "pilot_frames"
    message = said(short)
    assert message == (
        SHORT_STACK + " rests on 40 frames; below 300, read noise can be "
        "reported as small particle events. Use at least 300 dark frames "
        "per stack")
    message = said(full, pilot_frames=299)
    assert more_pilot in message and more_frames not in message
    assert "not finite" not in message
    message = said(short, pilot_frames=11)
    assert message.endswith(
        "Use at least 300 dark frames per stack. Leave pilot_frames at 300 "
        "or more")
    # whichever of the stacks is the short one
    assert more_frames in said(short, full) and more_frames in said(full, short)
    # frames that were never written leave fewer frames than the stack holds
    partly = _dark_image_stack(frames=400)
    partly[40:] = np.nan
    written = int(np.count_nonzero(np.linspace(0, 399, 300).astype(int) < 40))
    assert 20 <= written <= 40
    message = said(partly)
    assert f"rests on {written} frames" in message and "not finite" in message
    assert more_frames not in message and more_pilot not in message
    assert project_image_events(partly).event_widths.tolist() == [
        width for width, _ in EXPECTED]
    # one pixel that is finite in three of its frames counts for the stack
    thin = full.copy()
    thin[3:, 2, 3] = np.nan
    for stacks in ((thin,), (thin, full), (full, thin)):
        message = said(*stacks)
        assert "rests on 3 frames" in message and "not finite" in message
        assert more_frames not in message and more_pilot not in message
    # one frame is one frame
    lone = full.copy()
    lone[1:, 2, 3] = np.nan
    assert "rests on 1 frame; below 300" in said(lone)
    # a missing value that still leaves 300 frames is not a cause
    longer = _dark_image_stack(frames=320)
    longer[0, 2, 3] = np.nan
    assert not warned(longer, pilot_frames=320)
    message = said(short, longer, pilot_frames=320)
    assert more_frames in message and "not finite" not in message
    # a pixel with no finite value has no scale at all, so it is not counted
    dead = full.copy()
    dead[:, 2, 3] = np.nan
    assert not warned(dead)

    # what the warning is about: frames that hold read noise and nothing else
    rng = np.random.default_rng(0)
    noise = np.rint(PEDESTAL + rng.normal(0.0, 3.0, (300, 64, 200)))
    in_noise = project_image_events(noise[:20])
    assert in_noise.n_events >= 3
    assert in_noise.event_widths.max() <= 2
    assert in_noise.column_charges_adu.max() < 30.0
    assert "no usable" in _raises(ValueError, project_image_events, noise)


def _scale_by_pixel(stack: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median and median absolute deviation of each pixel's finite values."""

    data = stack.astype(np.float32)
    centre = np.full(data.shape[1:], np.nan, dtype=np.float32)
    spread = np.full(data.shape[1:], np.nan, dtype=np.float32)
    for row, column in np.ndindex(*data.shape[1:]):
        finite = data[:, row, column]
        finite = finite[np.isfinite(finite)]
        if finite.size:
            centre[row, column] = np.median(finite)
            spread[row, column] = np.median(np.abs(finite - centre[row, column]))
    return centre, spread


def test_a_value_that_is_not_finite_costs_only_its_own_frame() -> None:
    """A pixel's dark level is measured from the frames in which it is finite."""

    # four pixels that stay joined, through (11, 21), when (12, 21) is lost
    planted = {10: [(12, 20, 900.0), (12, 21, 600.0), (12, 22, 500.0),
                    (11, 21, 700.0)],
               33: [(5, 30, 400.0)]}
    clean = _dark_image_stack(planted=planted, saturated={})
    expected = project_image_events(clean)
    assert expected.event_widths.tolist() == [3, 1]
    assert np.all(np.abs(expected.column_charges_adu
                         - [900.0, 1300.0, 500.0, 400.0]) <= 8.0)
    for value in (np.nan, np.inf, -np.inf):
        # under the event, in a frame other than the event's
        stack = clean.copy()
        stack[30, 12, 21] = value
        events = project_image_events(stack)
        assert events.event_widths.tolist() == [3, 1], value
        assert np.all(np.abs(events.column_charges_adu
                             - expected.column_charges_adu) <= 1.0), value
        # a whole frame lost
        stack = clean.copy()
        stack[30] = value
        events = project_image_events(stack)
        assert events.event_widths.tolist() == [3, 1], value
    # in the event's own frame the event spans it and is dropped, as before
    stack = clean.copy()
    stack[10, 12, 21] = np.nan
    assert project_image_events(stack).event_widths.tolist() == [1]
    # frames that were never written do not hide the events of the others
    stack = clean.copy()
    stack[35:] = np.nan
    assert project_image_events(stack).event_widths.tolist() == [3, 1]
    # a pixel with no finite value has no dark level: an event across it is
    # dropped in every frame, and an event elsewhere is kept
    stack = clean.copy()
    stack[:, 12, 21] = np.nan
    assert project_image_events(stack).event_widths.tolist() == [1]
    master, sigma, values = cal._image_event_scale(
        stack, pilot_frames=300, minimum_sigma_adu=0.5)
    assert np.isnan(master[12, 21]) and np.isnan(sigma[12, 21])
    assert np.count_nonzero(~np.isfinite(master)) == 1
    assert values == FRAMES
    # the same when only the frames that give the dark level lack the pixel:
    # the event's own frame holds a value there, but nothing to compare it to
    longer = _dark_image_stack(
        frames=80, planted={10: planted[10], 34: planted[33]}, saturated={})
    pilot = np.linspace(0, 79, 41).astype(int)
    assert 10 not in pilot and 34 not in pilot
    assert project_image_events(
        longer, pilot_frames=41).event_widths.tolist() == [3, 1]
    longer[pilot, 12, 21] = np.nan
    assert project_image_events(
        longer, pilot_frames=41).event_widths.tolist() == [1]
    # on finite frames the dark level and scale are what they were
    master, sigma, values = cal._image_event_scale(
        clean, pilot_frames=300, minimum_sigma_adu=0.5)
    pilot = clean.astype(np.float32)
    centre = np.median(pilot, axis=0)
    assert np.array_equal(master, centre)
    assert np.array_equal(sigma, np.maximum(
        1.4826 * np.median(np.abs(pilot - centre[None]), axis=0), 0.5))
    assert values == FRAMES
    # a pixel that is not finite in half of its frames is measured from the
    # other half, to the last bit, and no other pixel moves
    half = clean.copy()
    half[::2, 7, 7] = np.inf
    half[1::4, 9, 30] = -np.inf
    half[:, 12, 21] = np.nan
    master, sigma, values = cal._image_event_scale(
        half, pilot_frames=300, minimum_sigma_adu=0.5)
    centre, spread = _scale_by_pixel(half)
    assert np.isfinite(centre[7, 7]) and abs(centre[7, 7] - PEDESTAL) <= 2.0
    assert np.array_equal(master, centre, equal_nan=True)
    assert np.array_equal(
        sigma, np.maximum(1.4826 * spread, 0.5), equal_nan=True)
    assert np.count_nonzero(np.isnan(master)) == 1
    assert values == FRAMES // 2
    assert project_image_events(half).event_widths.tolist() == [1]


def test_each_planted_event_is_measured_once_and_summed_down_the_rows() -> None:
    stack = _dark_image_stack()
    # the faint pixels sit between the two thresholds, or the fixture is inert
    master, sigma, values = cal._image_event_scale(
        stack, pilot_frames=300, minimum_sigma_adu=0.5)
    for row, column in [(18, 34), (3, 12)]:
        excess = (stack[25, row, column] - master[row, column]) / sigma[row, column]
        assert 3.0 <= excess < 8.0, (row, column, excess)
    events = project_image_events(stack)
    assert events.n_events == len(EXPECTED)
    assert events.event_widths.tolist() == [width for width, _ in EXPECTED]
    expected = np.concatenate([charges for _, charges in EXPECTED])
    # each pixel is within the noise range of the dark level it sits on
    assert events.column_charges_adu.shape == expected.shape
    assert np.all(np.abs(events.column_charges_adu - expected) <= 8.0)


def test_an_event_at_any_detector_edge_is_dropped() -> None:
    kept = {3: [(10, 20, 400.0)]}
    for pixel in [(10, 0), (10, COLUMNS - 1), (0, 20), (ROWS - 1, 20)]:
        planted = dict(kept)
        planted[8] = [(pixel[0], pixel[1], 400.0)]
        events = project_image_events(
            _dark_image_stack(planted=planted, saturated={}))
        assert events.n_events == 1, pixel
        # one pixel in from the edge it is an event again
        row = min(max(pixel[0], 1), ROWS - 2)
        column = min(max(pixel[1], 1), COLUMNS - 2)
        planted[8] = [(row, column, 400.0)]
        events = project_image_events(
            _dark_image_stack(planted=planted, saturated={}))
        assert events.n_events == 2, pixel


def test_an_event_around_a_saturated_pixel_is_dropped() -> None:
    # three pixels joined through the diagonal, around a core at (10, 21)
    planted = {4: [(10, 20, 3000.0), (9, 21, 3000.0), (10, 22, 3000.0),
                   (15, 30, 400.0)]}
    with_core = project_image_events(
        _dark_image_stack(planted=planted, saturated={4: [(10, 21)]}))
    assert with_core.event_widths.tolist() == [1]
    assert abs(with_core.column_charges_adu[0] - 400.0) <= 8.0
    without = project_image_events(_dark_image_stack(planted=planted, saturated={}))
    assert without.event_widths.tolist() == [3, 1]
    # nonfinite pixels are treated the same way
    stack = _dark_image_stack(planted=planted, saturated={})
    stack[4, 10, 21] = np.nan
    assert project_image_events(stack).event_widths.tolist() == [1]
    # saturation elsewhere in the frame costs nothing
    far = project_image_events(
        _dark_image_stack(planted=planted, saturated={4: [(3, 3)]}))
    assert far.event_widths.tolist() == [3, 1]
    # the rule is the rectangle an event spans, as in the catalogue of record:
    # a lone pixel beside a saturated one does not span it and is kept
    lone = project_image_events(_dark_image_stack(
        planted={4: [(10, 20, 3000.0)]}, saturated={4: [(10, 21)]}))
    assert lone.event_widths.tolist() == [1]
    # the saturation level is the caller's: a 12-bit detector stops at 4095
    stack = _dark_image_stack(planted=planted, saturated={})
    stack[4, 10, 21] = 4095.0
    below = project_image_events(stack)
    assert below.event_widths.tolist() == [3, 1]
    assert abs(below.column_charges_adu[1] - (3000.0 + 4095.0 - PEDESTAL)) <= 8.0
    assert project_image_events(
        stack, saturation_adu=4095.0).event_widths.tolist() == [1]


def test_a_pixel_that_never_varies_takes_the_noise_floor() -> None:
    """Where the dark frames are constant the measured scale is zero."""

    stack = np.full((30, ROWS, COLUMNS), PEDESTAL)
    stack[6, 10, 10] += 3.0      # below eight times the 0.5 ADU floor
    stack[9, 12, 20] += 5.0      # above it
    stack[9, 12, 21] += 2.0      # a wing above three times the floor
    stack[9, 12, 22] += 1.0      # and one below
    events = project_image_events(stack)
    assert events.event_widths.tolist() == [2]
    assert events.column_charges_adu.tolist() == [5.0, 2.0]
    # a higher floor silences it
    assert "no usable" in _raises(
        ValueError, project_image_events, stack, minimum_sigma_adu=1.0)
    lower = project_image_events(stack, minimum_sigma_adu=0.25)
    assert lower.event_widths.tolist() == [1, 3]


def test_stacks_are_pooled_in_order_and_each_has_its_own_dark_level() -> None:
    first = _dark_image_stack(seed=1)
    second = _dark_image_stack(
        seed=2, frames=25, columns=31, pedestal=5000.0,
        planted={6: [(9, 9, 700.0), (9, 10, 100.0)], 11: [(14, 20, 900.0)]},
        saturated={})
    pooled = project_image_events(first, second)
    alone = [project_image_events(first), project_image_events(second)]
    assert alone[1].event_widths.tolist() == [2, 1]
    assert np.array_equal(pooled.event_widths, np.concatenate(
        [part.event_widths for part in alone]))
    assert np.array_equal(pooled.column_charges_adu, np.concatenate(
        [part.column_charges_adu for part in alone]))
    reverse = project_image_events(second, first)
    assert reverse.event_widths.tolist()[:2] == [2, 1]


class _OnDisk:
    """An array that can be sliced but never converted whole."""

    def __init__(self, data: np.ndarray) -> None:
        self._data, self.shape, self.dtype = data, data.shape, data.dtype
        self.most_values_at_once = 0

    def __getitem__(self, key):
        out = self._data[key]
        self.most_values_at_once = max(self.most_values_at_once, out.size)
        return out

    def __array__(self, *args, **kwargs):
        raise AssertionError("the whole stack was loaded")


def test_a_stack_kept_on_disk_is_read_in_pieces() -> None:
    planted = {index: [(5 + index % 10, 4 + index % 30, 300.0 + index)]
               for index in range(0, 130, 9)}
    stack = _dark_image_stack(frames=130, planted=planted, saturated={})
    # the default pilot takes every one of the 130 frames, so the dark level
    # too must be read a few rows at a time
    for pilot in (300, 31):
        lazy = _OnDisk(stack.astype(np.int32))
        events = project_image_events(lazy, pilot_frames=pilot)
        direct = project_image_events(stack, pilot_frames=pilot)
        assert events.n_events == len(planted)
        assert np.array_equal(events.column_charges_adu, direct.column_charges_adu)
        # no request larger than one batch of 50 frames
        assert 0 < lazy.most_values_at_once <= 50 * ROWS * COLUMNS, pilot
        assert lazy.most_values_at_once < stack.size // 2


def test_projection_arguments_are_validated() -> None:
    stack = _dark_image_stack()
    assert "at least one" in _raises(ValueError, project_image_events)
    assert "shape" in _raises(ValueError, project_image_events, stack[0])
    assert "shape" in _raises(ValueError, project_image_events, stack[:2])
    assert "numeric" in _raises(
        ValueError, project_image_events, stack.astype(str))
    assert "seed_sigma" in _raises(
        ValueError, project_image_events, stack, seed_sigma=3.0)
    assert "pilot_frames" in _raises(
        ValueError, project_image_events, stack, pilot_frames=0)
    quiet = _dark_image_stack(planted={}, saturated={})
    assert "no usable" in _raises(ValueError, project_image_events, quiet)
    # a nested list is accepted like an array
    assert project_image_events(stack.tolist()).n_events == len(EXPECTED)


def test_projected_events_are_validated_and_read_only() -> None:
    events = ProjectedEvents([10.0, 20.0, 30.0], [2, 1])
    assert events.n_events == 2
    assert events.column_charges_adu.dtype == np.float64
    assert not events.column_charges_adu.flags.writeable
    assert not events.event_widths.flags.writeable
    source = np.array([10.0, 20.0, 30.0])
    kept = ProjectedEvents(source, np.array([3]))
    source[0] = -1.0
    assert kept.column_charges_adu[0] == 10.0
    for charges, widths in [
        ([10.0, 20.0, 30.0], [2, 2]),      # widths do not sum to the charges
        ([10.0, 0.0, 30.0], [2, 1]),       # a charge that is not positive
        ([10.0, np.nan, 30.0], [2, 1]),
        ([10.0, 20.0, 30.0], [1.5, 1.5]),  # a fractional width
        ([10.0, 20.0, 30.0], [3, 0]),
        ([], []),
        ([[10.0, 20.0]], [2]),
        ([10.0, 20.0], [True, True]),
    ]:
        _raises(ValueError, ProjectedEvents, charges, widths)


# --- the event rate across exposures ---------------------------------------
def _counts_to_rate(exposure_ms, n_events, n_frames) -> EventRate:
    return cal._event_rate_from_counts(
        np.asarray(exposure_ms), np.asarray(n_events), np.asarray(n_frames))


def test_rate_line_is_the_weighted_fit_when_that_is_nonnegative() -> None:
    exposure = [100.0, 500.0, 1000.0, 5000.0]
    frames = [1000, 800, 600, 400]
    events = [14, 20, 25, 63]
    rate = _counts_to_rate(exposure, events, frames)
    intercept, slope, floor = _record_rate(exposure, events, frames)
    assert intercept > 0.005 and slope > 0.02
    assert np.isclose(rate.intercept_events_per_frame, intercept, rtol=1e-10)
    assert np.isclose(rate.slope_events_per_frame_per_second, slope, rtol=1e-10)
    assert rate.floor_events_per_frame == floor == 0.5 / 2801.0
    # the frame counts weigh the fit: swapping them moves the line
    other = _counts_to_rate(exposure, events, frames[::-1])
    assert not np.isclose(other.slope_events_per_frame_per_second, slope, rtol=1e-3)
    # the order the exposures arrive in does not
    shuffled = _counts_to_rate(exposure[::-1], events[::-1], frames[::-1])
    assert np.isclose(shuffled.slope_events_per_frame_per_second, slope, rtol=1e-12)
    assert np.isclose(shuffled.intercept_events_per_frame, intercept, rtol=1e-10)


def test_rate_line_goes_through_the_origin_rather_than_below_it() -> None:
    exposure = [100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0]
    frames = [808, 774, 810, 792, 785, 804]
    events = [0, 6, 5, 22, 45, 107]
    rate = _counts_to_rate(exposure, events, frames)
    intercept, slope, floor = _record_rate(exposure, events, frames)
    assert intercept == 0.0 and rate.intercept_events_per_frame == 0.0
    assert np.isclose(rate.slope_events_per_frame_per_second, slope, rtol=1e-10)
    assert rate.floor_events_per_frame == floor
    # the shortest exposure holds no event and still has a rate
    assert np.isclose(rate.events_per_frame(100.0), slope * 0.1, rtol=1e-10)


def test_one_exposure_gives_its_measured_rate_held_above_the_floor() -> None:
    rate = _counts_to_rate([2000.0], [30], [500])
    assert rate.intercept_events_per_frame == 30 / 500
    assert rate.slope_events_per_frame_per_second == 0.0
    assert rate.events_per_frame(2000.0) == 30 / 500
    empty = _counts_to_rate([100.0], [0], [500])
    assert empty.events_per_frame(100.0) == 0.5 / 501.0


def test_event_rate_reads_exposure_in_milliseconds_and_keeps_its_floor() -> None:
    rate = EventRate(0.01, 0.03, 0.002)
    assert np.isclose(rate.events_per_frame(2000.0), 0.01 + 0.03 * 2.0)
    assert np.isclose(rate.events_per_frame(1.0), 0.01 + 0.03 * 0.001)
    low = EventRate(0.0, 0.03, 0.002)
    assert low.events_per_frame(10.0) == 0.002          # line is 0.0003
    assert np.isclose(low.events_per_frame(100.0), 0.003)
    _raises(ValueError, rate.events_per_frame, 0.0)
    for bad in [(-0.1, 0.0, 0.0), (0.0, -0.1, 0.0), (0.0, 0.0, -1.0),
                (np.nan, 0.0, 0.0), (0.0, np.inf, 0.0)]:
        _raises(ValueError, EventRate, *bad)
    # the detector width is a whole number of columns, or not stated
    assert rate.detector_columns is None
    assert EventRate(0.01, 0.03, 0.002, 2000).detector_columns == 2000
    assert EventRate(0.01, 0.03, 0.002,
                     detector_columns=np.int64(64)).detector_columns == 64
    for bad in (0, -5, 64.0, True, "2000"):
        _raises(ValueError, EventRate, 0.01, 0.03, 0.002, bad)


SPECTRUM_COLUMNS = 240
PEDESTAL_1D = 500.0


def _dark_spectrum_stack(n_events: int, *, frames: int = 90, seed: int = 404,
                         charge: float = 150.0) -> np.ndarray:
    """Row-summed dark frames with ``n_events`` small particle events."""

    rng = np.random.default_rng(seed)
    dark = PEDESTAL_1D + rng.normal(0.0, 5.0, (frames, SPECTRUM_COLUMNS))
    for index in range(n_events):
        frame = (1 + 2 * index) % frames
        column = 10 + (7 * index) % (SPECTRUM_COLUMNS - 20)
        width = 1 + index % 3
        dark[frame, column:column + width] += charge + 20.0 * index
    return dark


def test_fit_event_rate_counts_the_events_of_each_dark_stack() -> None:
    planted = {5000.0: 30, 100.0: 0, 1000.0: 7, 500.0: 3}
    stacks = {exposure: _dark_spectrum_stack(count, frames=90 + int(exposure) % 7,
                                             seed=int(exposure))
              for exposure, count in planted.items()}
    rate = fit_event_rate(stacks)
    expected = _counts_to_rate(
        list(planted), list(planted.values()),
        [stacks[exposure].shape[0] for exposure in planted])
    assert rate.intercept_events_per_frame == expected.intercept_events_per_frame
    assert (rate.slope_events_per_frame_per_second
            == expected.slope_events_per_frame_per_second)
    assert rate.floor_events_per_frame == expected.floor_events_per_frame
    assert rate.slope_events_per_frame_per_second > 0.05
    # the line remembers the detector width it was counted on
    assert rate.detector_columns == SPECTRUM_COLUMNS
    assert expected.detector_columns is None
    # the same counts that the dark calibration itself makes
    for exposure, count in planted.items():
        temporal = cal.estimate_temporal_statistics(stacks[exposure])
        _, widths = cal._dark_events(
            stacks[exposure], temporal, saturation_adu=SATURATION,
            seed_sigma=8.0, growth_sigma=3.0)
        assert widths.size == count, exposure
    # whole numbers, fractions and NumPy numbers are exposures alike
    same = fit_event_rate({np.float64(5000.0): stacks[5000.0],
                           100: stacks[100.0],
                           Fraction(1000): stacks[1000.0],
                           np.int64(500): stacks[500.0]})
    assert same == rate


def test_fit_event_rate_refuses_what_cannot_give_a_line() -> None:
    first, second = _dark_spectrum_stack(4, seed=1), _dark_spectrum_stack(9, seed=2)
    _raises(TypeError, fit_event_rate, [first, second])
    _raises(TypeError, fit_event_rate, [(100.0, first), (1000.0, second)])
    # one exposure cannot give a slope: the calibration measures that rate itself
    for mapping in ({}, {1000.0: first}):
        assert "two or more" in _raises(ValueError, fit_event_rate, mapping)
    # an exposure is a number, in milliseconds
    for key in (True, np.True_, "200", "200ms", b"200", None, (200,)):
        message = _raises(TypeError, fit_event_rate, {key: first, 1000.0: second})
        assert "in milliseconds" in message, key
    for key in (0.0, -100.0, np.nan, np.inf):
        _raises(ValueError, fit_event_rate, {key: first, 1000.0: second})
    _raises(ValueError, fit_event_rate, {100.0: first[0], 1000.0: second})
    # a wider frame catches more events, so the widths must agree
    message = _raises(ValueError, fit_event_rate,
                      {100.0: first, 1000.0: second[:, :100]})
    assert "same number of detector columns" in message
    third = _dark_spectrum_stack(6, seed=5)
    message = _raises(ValueError, fit_event_rate,
                      {100.0: first, 1000.0: second, 2000.0: third[:, :100]})
    assert "same number of detector columns" in message

    class Repeated(dict):
        """A mapping that hands the same exposure over twice."""

        def __len__(self) -> int:
            return 2

        def items(self):
            return [(100.0, first), (100, second)]

    assert "only once" in _raises(ValueError, fit_event_rate, Repeated())


def test_fit_event_rate_counts_with_the_settings_it_is_given() -> None:
    """Each setting changes the count on a stack built to depend on it."""

    def counts(stack: np.ndarray, **settings) -> int:
        """Events counted in ``stack``, read back from the fitted line."""

        # paired with a stack that holds no event, the count is all that moves
        rate = fit_event_rate({1000.0: stack, 2000.0: quiet}, **settings)
        frames = [stack.shape[0], quiet.shape[0]]
        for n_events in range(20):
            line = _counts_to_rate([1000.0, 2000.0], [n_events, 0], frames)
            if (line.intercept_events_per_frame == rate.intercept_events_per_frame
                    and line.slope_events_per_frame_per_second
                    == rate.slope_events_per_frame_per_second):
                return n_events
        raise AssertionError("no count gives this line")

    rng = np.random.default_rng(5)
    quiet = PEDESTAL_1D + rng.normal(0.0, 5.0, (90, SPECTRUM_COLUMNS))
    base = PEDESTAL_1D + rng.normal(0.0, 5.0, (90, SPECTRUM_COLUMNS))

    # three events of 20 noise sd and two of 300
    mixed = base.copy()
    for index, column in enumerate((20, 60, 100)):
        mixed[3 + 5 * index, column] += 100.0
    for index, column in enumerate((140, 180)):
        mixed[40 + 5 * index, column] += 1500.0
    assert counts(mixed) == 5
    assert counts(mixed, seed_sigma=60.0) == 2

    # two peaks joined by a column of 5 noise sd
    bridged = base.copy()
    bridged[10, 100] += 400.0
    bridged[10, 101] += 25.0
    bridged[10, 102] += 400.0
    assert counts(bridged) == 1
    assert counts(bridged, growth_sigma=7.0) == 2

    # an event whose peak is above a lower saturation level is not counted
    bright = base.copy()
    bright[10, 100] += 4000.0
    bright[20, 30] += 300.0
    assert counts(bright) == 2
    assert counts(bright, saturation_adu=3000.0) == 1

    # where the dark frames never vary, the floor on the noise decides
    flat = np.full((60, SPECTRUM_COLUMNS), PEDESTAL_1D)
    flat[10, 100] += 5.0
    quiet_flat = np.full((60, SPECTRUM_COLUMNS), PEDESTAL_1D)
    rate = fit_event_rate({1000.0: flat, 2000.0: quiet_flat})
    assert rate.intercept_events_per_frame > 0.0
    rate = fit_event_rate({1000.0: flat, 2000.0: quiet_flat},
                          minimum_sigma_adu=1.0)
    assert rate.intercept_events_per_frame == 0.0
    assert rate.slope_events_per_frame_per_second == 0.0

    # the number of passes over the dark level is handed on as given
    seen: list[int] = []
    measure = cal.estimate_temporal_statistics

    def recording(*args, **keywords):
        seen.append(keywords["iterations"])
        return measure(*args, **keywords)

    cal.estimate_temporal_statistics = recording
    try:
        fit_event_rate({1000.0: mixed, 2000.0: quiet}, temporal_iterations=4)
        fit_event_rate({1000.0: mixed, 2000.0: quiet})
    finally:
        cal.estimate_temporal_statistics = measure
    assert seen == [4, 4, 2, 2]
    _raises(ValueError, fit_event_rate, {1000.0: mixed, 2000.0: quiet},
            seed_sigma=3.0)


# --- the calibration built from them ---------------------------------------
def _image_mode_events() -> ProjectedEvents:
    """A broad charge list, as image-mode dark frames give."""

    rng = np.random.default_rng(31)
    widths = rng.integers(1, 5, 2000)
    charges = np.exp(rng.uniform(np.log(40.0), np.log(40000.0), int(widths.sum())))
    return ProjectedEvents(charges, widths)


def _same_calibration(first, second) -> bool:
    return (np.array_equal(first.charge_samples_adu, second.charge_samples_adu)
            and first.column_incidence == second.column_incidence
            and np.array_equal(first.width_log_pmf, second.width_log_pmf)
            and first.exposure_ms == second.exposure_ms
            and first.n_source_events == second.n_source_events)


def test_particle_events_and_event_rate_make_the_particle_calibration() -> None:
    dark = _dark_spectrum_stack(12)
    events = _image_mode_events()
    rate = EventRate(0.0, 0.04, 0.001)
    built = calibrate_spectrum_dark(
        dark, exposure_ms=2000.0, particle_events=events, event_rate=rate)
    expected = build_spectrum_calibration(
        events.column_charges_adu, events.event_widths,
        events_per_frame=0.08, detector_columns=SPECTRUM_COLUMNS,
        exposure_ms=2000.0)
    assert _same_calibration(built.particle_calibration, expected)
    mean_width = events.column_charges_adu.size / events.n_events
    assert np.isclose(built.particle_calibration.column_incidence,
                      0.08 * mean_width / SPECTRUM_COLUMNS, rtol=1e-12)
    assert built.particle_calibration.charge_samples_adu.size == 4000
    # the dark level and variance still come from the row-summed stack
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        legacy = calibrate_spectrum_dark(dark, exposure_ms=2000.0)
    assert np.array_equal(built.master_adu, legacy.master_adu)
    assert np.array_equal(built.variance_adu2, legacy.variance_adu2)
    assert not _same_calibration(built.particle_calibration,
                                 legacy.particle_calibration)


def test_without_an_event_rate_the_rate_is_measured_in_the_dark_stack() -> None:
    events = _image_mode_events()
    mean_width = events.column_charges_adu.size / events.n_events
    dark = _dark_spectrum_stack(12)
    built = calibrate_spectrum_dark(
        dark, exposure_ms=1000.0, particle_events=events).particle_calibration
    assert np.isclose(built.column_incidence,
                      (12 / 90) * mean_width / SPECTRUM_COLUMNS, rtol=1e-12)
    # a stack with no event no longer stops the calibration: the floor applies
    quiet = _dark_spectrum_stack(0)
    built = calibrate_spectrum_dark(
        quiet, exposure_ms=100.0, particle_events=events).particle_calibration
    assert np.isclose(built.column_incidence,
                      (0.5 / 91.0) * mean_width / SPECTRUM_COLUMNS, rtol=1e-12)
    # and a fitted rate takes over from the measured one
    rate = EventRate(0.0, 0.5, 0.0001)
    built = calibrate_spectrum_dark(
        quiet, exposure_ms=100.0, particle_events=events,
        event_rate=rate).particle_calibration
    assert np.isclose(built.column_incidence,
                      0.05 * mean_width / SPECTRUM_COLUMNS, rtol=1e-12)


def test_without_particle_events_the_old_route_is_unchanged_and_warns() -> None:
    dark = _dark_spectrum_stack(12)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        legacy = calibrate_spectrum_dark(dark, exposure_ms=1000.0)
    messages = [str(item.message) for item in caught
                if issubclass(item.category, UserWarning)]
    assert len(messages) == 1 and "image-mode" in messages[0]
    assert "12 events" in messages[0]
    temporal = cal.estimate_temporal_statistics(dark)
    charges, widths = cal._dark_events(
        dark, temporal, saturation_adu=SATURATION, seed_sigma=8.0, growth_sigma=3.0)
    expected = build_spectrum_calibration(
        charges, widths, events_per_frame=12 / 90,
        detector_columns=SPECTRUM_COLUMNS, exposure_ms=1000.0)
    assert _same_calibration(legacy.particle_calibration, expected)
    # with the image-mode events there is nothing to warn about
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        calibrate_spectrum_dark(dark, exposure_ms=1000.0,
                                particle_events=_image_mode_events())
    assert not caught
    message = _raises(ValueError, calibrate_spectrum_dark,
                      _dark_spectrum_stack(0), exposure_ms=1000.0)
    assert "particle_events" in message
    _raises(TypeError, calibrate_spectrum_dark, dark, exposure_ms=1000.0,
            particle_events=(charges, widths))
    _raises(TypeError, calibrate_spectrum_dark, dark, exposure_ms=1000.0,
            particle_events=_image_mode_events(), event_rate=0.05)


def test_an_event_rate_alone_sets_how_often_the_stacks_own_charges_occur() -> None:
    dark = _dark_spectrum_stack(12)
    rate = EventRate(0.0, 0.5, 0.0001)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        built = calibrate_spectrum_dark(
            dark, exposure_ms=1000.0, event_rate=rate).particle_calibration
        measured = calibrate_spectrum_dark(
            dark, exposure_ms=1000.0).particle_calibration
    # the charges are the stack's own either way, so both calls warn
    assert len(caught) == 2
    assert all("12 events" in str(item.message) for item in caught)
    assert np.array_equal(built.charge_samples_adu, measured.charge_samples_adu)
    assert np.array_equal(built.width_log_pmf, measured.width_log_pmf)
    assert np.isclose(built.column_incidence / measured.column_incidence,
                      0.5 / (12 / 90), rtol=1e-12)


def test_an_event_rate_holds_only_for_the_detector_width_it_was_fitted_on() -> None:
    events = _image_mode_events()
    dark = _dark_spectrum_stack(12)
    narrow = dark[:, :100]
    rate = fit_event_rate({1000.0: dark, 2000.0: _dark_spectrum_stack(20, seed=3)})
    assert rate.detector_columns == SPECTRUM_COLUMNS
    built = calibrate_spectrum_dark(
        dark, exposure_ms=1000.0, particle_events=events, event_rate=rate)
    message = _raises(ValueError, calibrate_spectrum_dark, narrow,
                      exposure_ms=1000.0, particle_events=events, event_rate=rate)
    assert "event_rate" in message and "240" in message and "100" in message
    # on the stack's own charges too, and through the calibrator
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _raises(ValueError, calibrate_spectrum_dark, narrow,
                exposure_ms=1000.0, event_rate=rate)
    _raises(ValueError, SpectrumCalibrator.fit, narrow,
            exposure_ms=1000.0, gain_e_per_adu=GAIN,
            particle_events=events, event_rate=rate)
    # a line fitted on a narrower detector is refused on a wider stack as well
    narrow_rate = fit_event_rate(
        {1000.0: narrow, 2000.0: _dark_spectrum_stack(20, seed=3)[:, :100]})
    assert narrow_rate.detector_columns == 100
    message = _raises(ValueError, calibrate_spectrum_dark, dark,
                      exposure_ms=1000.0, particle_events=events,
                      event_rate=narrow_rate)
    assert "event_rate" in message and "240" in message and "100" in message
    # a line of the stack's width is used with the stack's own charges too
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        own = calibrate_spectrum_dark(
            dark, exposure_ms=1000.0, event_rate=rate).particle_calibration
        measured = calibrate_spectrum_dark(
            dark, exposure_ms=1000.0).particle_calibration
    assert np.isclose(own.column_incidence / measured.column_incidence,
                      rate.events_per_frame(1000.0) / (12 / 90), rtol=1e-12)
    # a line written out by hand states no width and is used as it stands
    by_hand = EventRate(rate.intercept_events_per_frame,
                        rate.slope_events_per_frame_per_second,
                        rate.floor_events_per_frame)
    same = calibrate_spectrum_dark(
        dark, exposure_ms=1000.0, particle_events=events, event_rate=by_hand)
    assert _same_calibration(same.particle_calibration, built.particle_calibration)
    on_narrow = calibrate_spectrum_dark(
        narrow, exposure_ms=1000.0, particle_events=events, event_rate=by_hand)
    assert np.isclose(on_narrow.particle_calibration.column_incidence
                      / built.particle_calibration.column_incidence,
                      SPECTRUM_COLUMNS / 100, rtol=1e-12)


def test_particle_events_wider_than_the_spectrum_are_refused_by_name() -> None:
    dark = _dark_spectrum_stack(12)
    wide = ProjectedEvents(np.full(SPECTRUM_COLUMNS + 3, 50.0),
                           [SPECTRUM_COLUMNS + 1, 2])
    message = _raises(ValueError, calibrate_spectrum_dark, dark,
                      exposure_ms=1000.0, particle_events=wide)
    assert "particle_events" in message and "(1 of 2)" in message
    assert str(SPECTRUM_COLUMNS) in message
    message = _raises(ValueError, SpectrumCalibrator.fit, dark,
                      exposure_ms=1000.0, gain_e_per_adu=GAIN,
                      particle_events=wide)
    assert "particle_events" in message
    # an event as wide as the detector is still an event of that detector
    fits = ProjectedEvents(np.full(SPECTRUM_COLUMNS + 2, 50.0),
                           [SPECTRUM_COLUMNS, 2])
    built = calibrate_spectrum_dark(dark, exposure_ms=1000.0, particle_events=fits)
    assert built.particle_calibration.n_source_events == 2


def test_the_short_list_warning_names_the_line_that_called_the_package() -> None:
    dark = _dark_spectrum_stack(12)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        first = inspect.currentframe().f_lineno + 1
        calibrate_spectrum_dark(dark, exposure_ms=1000.0)
        second = inspect.currentframe().f_lineno + 1
        SpectrumCalibrator.fit(dark, exposure_ms=1000.0, gain_e_per_adu=GAIN)
    assert len(caught) == 2
    for item, line in zip(caught, (first, second)):
        assert "image-mode" in str(item.message)
        assert issubclass(item.category, UserWarning)
        assert Path(item.filename).name == Path(__file__).name
        assert item.lineno == line


def test_a_script_run_from_the_package_folder_is_still_named() -> None:
    """With every caller in the package folder, no line lies outside it."""

    package = Path(cal.__file__).resolve().parent
    script = "\n".join([
        "import sys, warnings",
        f"sys.path.insert(0, {str(package.parent)!r})",
        "import numpy as np",
        "from racer_raman import project_image_events",
        "stack = np.full((40, 12, 12), 600.0)",
        "stack[::2] += 1.0",
        "stack[5, 6, 6] += 500.0",
        "with warnings.catch_warnings(record=True) as caught:",
        "    warnings.simplefilter('always')",
        "    project_image_events(stack)",
        "print(len(caught), caught[0].filename, caught[0].lineno)",
    ])
    done = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script],
        cwd=package, capture_output=True, text=True, timeout=600,
    )
    assert done.returncode == 0, done.stderr[-300:]
    # the line of the script that made the call, not a place past the stack
    assert done.stdout.split() == ["1", "<string>", "10"], done.stdout


def _sample_spectra(frames: int = 60, seed: int = 9) -> np.ndarray:
    """Open-shutter spectra of one sample, with the noise of its light."""

    rng = np.random.default_rng(seed)
    columns = np.arange(SPECTRUM_COLUMNS, dtype=float)
    signal = 400.0 + 9000.0 * np.exp(-0.5 * ((columns - 60.0) / 12.0) ** 2)
    return (PEDESTAL_1D + signal[None, :]
            + rng.normal(0.0, 1.0, (frames, SPECTRUM_COLUMNS))
            * np.sqrt(25.0 + signal[None, :] / GAIN))


def test_spectrum_calibrator_takes_both_and_matches_the_dark_calibration() -> None:
    dark = _dark_spectrum_stack(12)
    events, rate = _image_mode_events(), EventRate(0.0, 0.04, 0.001)
    calibrator = SpectrumCalibrator.fit(
        dark, exposure_ms=1000.0, gain_e_per_adu=GAIN, particle_events=events,
        event_rate=rate)
    expected = calibrate_spectrum_dark(
        dark, exposure_ms=1000.0, particle_events=events, event_rate=rate)
    assert _same_calibration(calibrator._dark.particle_calibration,
                             expected.particle_calibration)
    measured = SpectrumCalibrator.fit(
        dark, exposure_ms=1000.0, gain_e_per_adu=GAIN, particle_events=events)
    assert np.isclose(
        measured._dark.particle_calibration.column_incidence
        / calibrator._dark.particle_calibration.column_incidence,
        (12 / 90) / 0.04, rtol=1e-12)
    _raises(TypeError, SpectrumCalibrator.fit, dark, exposure_ms=1000.0,
            gain_e_per_adu=GAIN, particle_events="events")
    _raises(TypeError, SpectrumCalibrator.fit, dark, exposure_ms=1000.0,
            gain_e_per_adu=GAIN, particle_events=events, event_rate=(0.0, 0.04))


def test_a_large_event_needs_the_image_mode_charges() -> None:
    """The dark stack's own events reach 370 ADU; the planted one is far larger."""

    dark, sample = _dark_spectrum_stack(12), _sample_spectra()
    truth = np.median(sample, axis=0)
    hit = 150
    raw = sample[0].copy()
    raw[hit] += 6000.0
    raw[hit + 1] += 2500.0
    noise = float(np.sqrt(np.var(sample[:, hit])))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sparse = SpectrumCalibrator.fit(
            dark, exposure_ms=1000.0, gain_e_per_adu=GAIN)
    assert sparse._dark.particle_calibration.charge_samples_adu.max() < 400.0
    matched = SpectrumCalibrator.fit(
        dark, exposure_ms=1000.0, gain_e_per_adu=GAIN,
        particle_events=_image_mode_events())

    left_sparse = sparse.correct(raw)[hit:hit + 2] - truth[hit:hit + 2]
    corrected, info = matched.correct(raw, return_info=True)
    left_matched = corrected[hit:hit + 2] - truth[hit:hit + 2]
    assert np.all(info.corrected_mask[hit:hit + 2])
    assert np.max(np.abs(left_matched)) < 5.0 * noise
    assert np.max(np.abs(left_sparse)) > 20.0 * noise
    # and the reported variance covers what is left
    assert np.all(np.isfinite(info.variance_adu2[hit:hit + 2]))
    assert np.all(np.abs(left_matched)
                  <= 3.0 * np.sqrt(info.variance_adu2[hit:hit + 2]))


def test_the_bundled_events_mark_the_half_the_paper_built_its_charges_from() -> None:
    path = (Path(__file__).resolve().parents[1] / "data" / "spectrum"
            / "projected_particle_events.npz")
    with np.load(path, allow_pickle=False) as saved:
        assert sorted(saved.files) == [
            "column_charges_adu", "event_widths", "library_event"]
        charges, widths = saved["column_charges_adu"], saved["event_widths"]
        keep = saved["library_event"]
    events = ProjectedEvents(charges, widths)
    assert (events.n_events, charges.size) == (2465, 8505)
    assert keep.dtype == bool and keep.shape == widths.shape
    # as the data README builds it
    library = ProjectedEvents(charges[np.repeat(keep, widths)], widths[keep])
    assert (library.n_events, library.column_charges_adu.size) == (1251, 4276)
    assert library.column_charges_adu.max() < charges.max()
    # the line the data README quotes is the fit to the counts of the
    # calibration frames, for the full detector width
    readme = (path.parents[1] / "README.md").read_text(encoding="utf-8")
    quoted = re.search(r"EventRate\(([^)]*)\)", readme).group(1)
    intercept, slope, floor, columns = (part.strip() for part in quoted.split(","))
    line = EventRate(float(intercept), float(slope), float(floor),
                     detector_columns=int(columns.split("=")[1]))
    frames = [808, 774, 810, 792, 785, 804]
    fitted = _counts_to_rate([100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0],
                             [0, 6, 5, 22, 45, 107], frames)
    assert line.detector_columns == 2000
    assert line.intercept_events_per_frame == fitted.intercept_events_per_frame == 0.0
    assert np.isclose(line.slope_events_per_frame_per_second,
                      fitted.slope_events_per_frame_per_second, rtol=1e-12)
    assert line.floor_events_per_frame == fitted.floor_events_per_frame
    assert f"{sum(frames):,} " in readme
    assert np.isclose(line.events_per_frame(1000.0), 0.0268, atol=5e-5)


def main() -> int:
    tests = [value for name, value in sorted(globals().items())
             if name.startswith("test_") and callable(value)]
    failed = 0
    for test in tests:
        try:
            test()
            print("PASS  %s" % test.__name__)
        except Exception as error:  # noqa: BLE001 - a test runner reports all
            failed += 1
            print("FAIL  %s" % test.__name__)
            line = traceback.format_exc().strip().splitlines()[-1]
            print("      %s" % line[:200])
    print("\n%d/%d passed" % (len(tests) - failed, len(tests)))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
