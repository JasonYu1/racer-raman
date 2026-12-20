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

import sys
import traceback
import warnings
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
ROWS, COLUMNS, FRAMES = 24, 40, 40
PEDESTAL = 600.0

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
    columns: int = COLUMNS,
    pedestal: float = PEDESTAL,
    planted: dict | None = None,
    saturated: dict | None = None,
) -> np.ndarray:
    """Whole-number dark frames whose noise never reaches the growth threshold."""

    rng = np.random.default_rng(seed)
    stack = pedestal + rng.integers(-2, 3, (frames, ROWS, columns)).astype(float)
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


def test_each_planted_event_is_measured_once_and_summed_down_the_rows() -> None:
    stack = _dark_image_stack()
    # the faint pixels sit between the two thresholds, or the fixture is inert
    master, sigma = cal._image_event_scale(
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
        self.largest_request = 0

    def __getitem__(self, key):
        out = self._data[key]
        self.largest_request = max(self.largest_request, out.shape[0])
        return out

    def __array__(self, *args, **kwargs):
        raise AssertionError("the whole stack was loaded")


def test_a_stack_kept_on_disk_is_read_in_pieces() -> None:
    planted = {index: [(5 + index % 10, 4 + index % 30, 300.0 + index)]
               for index in range(0, 130, 9)}
    stack = _dark_image_stack(frames=130, planted=planted, saturated={})
    lazy = _OnDisk(stack.astype(np.int32))
    events = project_image_events(lazy, pilot_frames=31)
    direct = project_image_events(stack, pilot_frames=31)
    assert events.n_events == len(planted)
    assert np.array_equal(events.column_charges_adu, direct.column_charges_adu)
    assert 0 < lazy.largest_request <= 50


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
    assert rate == expected
    assert rate.slope_events_per_frame_per_second > 0.05
    # the same counts that the dark calibration itself makes
    for exposure, count in planted.items():
        temporal = cal.estimate_temporal_statistics(stacks[exposure])
        _, widths = cal._dark_events(
            stacks[exposure], temporal, saturation_adu=SATURATION,
            seed_sigma=8.0, growth_sigma=3.0)
        assert widths.size == count, exposure
    _raises(TypeError, fit_event_rate, [stacks[100.0]])
    _raises(ValueError, fit_event_rate, {})
    _raises(ValueError, fit_event_rate, {0.0: stacks[100.0]})
    _raises(ValueError, fit_event_rate, {100.0: stacks[100.0][0]})
    _raises(ValueError, fit_event_rate, {100.0: stacks[100.0], 100: stacks[500.0],
                                         "100": stacks[500.0]})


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


def _reference_stack(frames: int = 60, seed: int = 9) -> np.ndarray:
    rng = np.random.default_rng(seed)
    columns = np.arange(SPECTRUM_COLUMNS, dtype=float)
    signal = 400.0 + 9000.0 * np.exp(-0.5 * ((columns - 60.0) / 12.0) ** 2)
    return (PEDESTAL_1D + signal[None, :]
            + rng.normal(0.0, 1.0, (frames, SPECTRUM_COLUMNS))
            * np.sqrt(25.0 + signal[None, :] / 4.0))


def test_spectrum_calibrator_takes_both_and_matches_the_dark_calibration() -> None:
    dark, reference = _dark_spectrum_stack(12), _reference_stack()
    events, rate = _image_mode_events(), EventRate(0.0, 0.04, 0.001)
    calibrator = SpectrumCalibrator.fit(
        dark, reference, exposure_ms=1000.0, particle_events=events,
        event_rate=rate)
    expected = calibrate_spectrum_dark(
        dark, exposure_ms=1000.0, particle_events=events, event_rate=rate)
    assert _same_calibration(calibrator._dark.particle_calibration,
                             expected.particle_calibration)
    measured = SpectrumCalibrator.fit(
        dark, reference, exposure_ms=1000.0, particle_events=events)
    assert np.isclose(
        measured._dark.particle_calibration.column_incidence
        / calibrator._dark.particle_calibration.column_incidence,
        (12 / 90) / 0.04, rtol=1e-12)
    _raises(TypeError, SpectrumCalibrator.fit, dark, reference,
            exposure_ms=1000.0, particle_events="events")
    _raises(TypeError, SpectrumCalibrator.fit, dark, reference,
            exposure_ms=1000.0, particle_events=events, event_rate=(0.0, 0.04))


def test_a_large_event_needs_the_image_mode_charges() -> None:
    """The dark stack's own events reach 370 ADU; the planted one is far larger."""

    dark, reference = _dark_spectrum_stack(12), _reference_stack()
    truth = np.median(reference, axis=0)
    hit = 150
    raw = reference[0].copy()
    raw[hit] += 6000.0
    raw[hit + 1] += 2500.0
    noise = float(np.sqrt(np.var(reference[:, hit])))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sparse = SpectrumCalibrator.fit(dark, reference[1:], exposure_ms=1000.0)
    assert sparse._dark.particle_calibration.charge_samples_adu.max() < 400.0
    matched = SpectrumCalibrator.fit(
        dark, reference[1:], exposure_ms=1000.0,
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
