"""Checks on the image calibration with several exposures, and with one.

Runnable directly (``python tests/test_exposures.py``) so it needs nothing
beyond the package's own dependencies; the ``test_`` names also let pytest
collect it if that is ever added.

The synthetic detector has what makes a real one hard to calibrate.  The lit
rows form a tilted stripe.  A stretch of columns holds almost no light.  And
light keeps falling on the detector while it is read out: each row passes the
lit rows on its way to the readout register, so every row behind them collects
light that does not depend on the exposure time.  At the shortest exposure
that light is brighter than the sample's.
"""
from __future__ import annotations

import dataclasses
import pickle
import sys
import traceback
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from racer_raman import (  # noqa: E402
    ImageCalibrator,
    ImageConfig,
    calibrate_image,
    clean_image,
    fit_instrument_background,
    locate_trace,
)
from racer_raman._filters import running_median  # noqa: E402
from racer_raman import calibration as cal  # noqa: E402
from racer_raman import optical_profile as optics  # noqa: E402
from racer_raman import workflow  # noqa: E402

ROWS, COLUMNS, FRAMES = 72, 240, 24
DARK_LEVEL, READ_SIGMA = 500.0, 4.0
EXPOSURES = (100, 500, 2000)
# time in which a row collects, from each lit row it passes, as much light as
# during this many milliseconds of exposure
READOUT_MS = 60.0
DIM = slice(100, 140)
CENTER = 18.0 + 5.0 * np.arange(COLUMNS) / (COLUMNS - 1)


def _profile() -> np.ndarray:
    rows = np.arange(ROWS, dtype=float)[:, None]
    shape = np.exp(-0.5 * ((rows - CENTER[None, :]) / 2.2) ** 2)
    return shape / shape.sum(axis=0)


def _rate() -> np.ndarray:
    """Light of each column, in ADU per millisecond."""

    column = np.arange(COLUMNS, dtype=float)
    rate = np.full(COLUMNS, 2.0)
    for center, height in ((30.0, 10.0), (75.0, 5.0), (180.0, 7.0)):
        rate += height * np.exp(-0.5 * ((column - center) / 3.0) ** 2)
    rate[DIM] = 0.05
    return rate


def _readout_light() -> np.ndarray:
    light = _profile() * _rate()[None, :]
    return READOUT_MS * (np.cumsum(light, axis=0) - light)


@lru_cache(maxsize=None)
def _stacks(exposure_ms: int, brighter: float = 1.0) -> tuple:
    """Closed- and open-shutter frames of one exposure; events in the former."""

    rng = np.random.default_rng(exposure_ms)
    shape = (FRAMES, ROWS, COLUMNS)
    closed = DARK_LEVEL + rng.normal(0.0, READ_SIGMA, shape)
    n_events = 5 + exposure_ms // 100
    for index in range(n_events):
        frame = index % FRAMES
        row = 4 + (13 * index) % (ROWS - 10)
        column = 5 + (29 * index) % (COLUMNS - 12)
        closed[frame, row : row + 2, column : column + 3] += 300.0 + 90.0 * index
    light = _profile() * _rate()[None, :] * exposure_ms * brighter
    mean = light + _readout_light()
    opened = DARK_LEVEL + mean + rng.normal(0.0, 1.0, shape) * np.sqrt(
        READ_SIGMA**2 + mean / 0.7
    )
    return closed.astype(np.float32), opened.astype(np.float32), n_events


def _series(**options) -> dict:
    return {ms: _stacks(ms, **options)[:2] for ms in EXPOSURES}


@lru_cache(maxsize=None)
def _calibration(exposure_ms: int, with_series: bool):
    closed, opened, _ = _stacks(exposure_ms)
    fitted = ImageCalibrator.fit(
        closed, opened, exposure_series=_series() if with_series else None
    )
    return fitted._calibration


class _Labels(list):
    """What the package asks of the labels of a pandas table."""

    has_duplicates = False

    def unique(self) -> _Labels:
        return _Labels(dict.fromkeys(self))

    def tolist(self) -> list:
        return list(self)


class _FrameRowIndex:
    nlevels, names, has_duplicates = 2, ("frame", "row"), False

    def __init__(self, n_frames: int, n_rows: int) -> None:
        self._labels = {
            "frame": [frame for frame in range(n_frames) for _ in range(n_rows)],
            "row": list(range(n_rows)) * n_frames,
        }

    def __len__(self) -> int:
        return len(self._labels["row"])

    def get_level_values(self, name: str) -> _Labels:
        return _Labels(self._labels[name])


class _Table:
    """An image stack as ``read_image_zarr`` returns it, without pandas."""

    def __init__(self, frames: np.ndarray, first_column: int = 0) -> None:
        self.attrs: dict = {}
        self.columns = _Labels(
            range(first_column, first_column + frames.shape[2])
        )
        self.index = _FrameRowIndex(*frames.shape[:2])
        self._values = frames.reshape(-1, frames.shape[2])

    def to_numpy(self) -> np.ndarray:
        return self._values


def _misplaced(profile: np.ndarray, columns: slice) -> float:
    """Share of the light that a profile puts in wrong rows, typical column."""

    difference = np.abs(np.asarray(profile, float) - _profile())[:, columns]
    return float(0.5 * np.median(difference.sum(axis=0)))


def test_a_series_gives_the_lit_rows_the_background_and_all_events() -> None:
    result = _calibration(100, True)
    assert np.abs(result.trace_center_rows - CENTER).max() <= 1.5
    background = result.background_adu - result.dark_master_adu
    truth = _readout_light()
    error = background - truth
    assert abs(np.median(error)) < 0.5, np.median(error)
    assert np.std(error) < 0.05 * np.sqrt(np.mean(truth**2)), np.std(error)
    planted = sum(_stacks(ms)[2] for ms in EXPOSURES)
    assert result.n_dark_events == planted, (result.n_dark_events, planted)


def test_dim_columns_take_the_profile_of_the_longest_exposure() -> None:
    """At 100 ms a dim column holds five ADU in all, far below the noise."""

    with_series = _misplaced(_calibration(100, True).model.profile, DIM)
    alone = _misplaced(_calibration(100, False).model.profile, DIM)
    assert with_series < 0.25, with_series
    assert alone > 2.0 * with_series, (alone, with_series)
    lit = _misplaced(_calibration(100, True).model.profile, slice(0, 95))
    assert lit < 0.1, lit


def test_one_exposure_finds_the_lit_rows_behind_the_readout_light() -> None:
    closed, opened, _ = _stacks(100)
    light = np.median(opened, axis=0) - np.median(closed, axis=0)
    lit = np.r_[0:95, 145:COLUMNS]
    # The test is only worth something if the rows behind the lit ones are
    # brighter than the lit rows themselves.
    brightest = np.argmax(cal.ndi.uniform_filter1d(light, 9, axis=1), axis=0)
    assert np.median(np.abs(brightest - CENTER)[lit]) > 5.0
    result = _calibration(100, False)
    assert np.abs(result.trace_center_rows - CENTER)[lit].max() <= 2.5
    estimate = (result.background_adu - result.dark_master_adu)[:, lit]
    truth = _readout_light()[:, lit]
    rms = np.sqrt(np.mean((estimate - truth) ** 2))
    assert rms < 0.1 * np.sqrt(np.mean(truth**2)), rms


def test_light_outside_the_spectrum_adds_its_shot_noise() -> None:
    """The background that a series measures, or with one exposure all of it."""

    for with_series in (True, False):
        fitted = _calibration(100, with_series)
        light = fitted.background_adu - fitted.dark_master_adu
        assert np.any(light) and np.any(fitted.diffuse_photo_adu)
        if not with_series:
            light = light + fitted.diffuse_photo_adu
        expected = fitted.dark_variance_adu2 + np.maximum(light, 0.0) / 0.7
        pixels = fitted.model.support_y, fitted.model.support_x
        noise = fitted.model.support_detector_variance_adu2
        assert np.allclose(noise, expected[pixels], rtol=1.0e-12), with_series
        # and the light is that which the frames were made with
        truth = fitted.dark_variance_adu2 + _readout_light() / 0.7
        assert abs(np.median(noise / truth[pixels]) - 1.0) < 0.05, with_series


def test_an_exposure_shorter_than_the_time_of_one_row() -> None:
    """Each row then collects more light from a lit row it passes than the
    lit row did during the exposure."""

    closed, opened, _ = _stacks(50)
    lit = np.r_[0:95, 145:COLUMNS]
    result = ImageCalibrator.fit(closed, opened)._calibration
    assert np.abs(result.trace_center_rows - CENTER)[lit].max() <= 3.0
    estimate = (result.background_adu - result.dark_master_adu)[:, lit]
    truth = _readout_light()[:, lit]
    rms = np.sqrt(np.mean((estimate - truth) ** 2))
    assert rms < 0.1 * np.sqrt(np.mean(truth**2)), rms


def test_the_readout_light_does_not_depend_on_the_rows_used() -> None:
    closed, opened, _ = _stacks(100)
    expected = _calibration(100, False).background_adu
    for half_width in (8, 15, 30):
        result = calibrate_image(
            closed, opened, np.zeros((ROWS, COLUMNS)),
            trace_half_width_rows=half_width)
        assert np.array_equal(result.background_adu, expected), half_width


def test_either_end_of_the_detector_may_be_read_first() -> None:
    closed, opened, _ = _stacks(100)
    light = np.median(opened, axis=0) - np.median(closed, axis=0)
    one = optics.estimate_readout_light(light, 20)
    other = optics.estimate_readout_light(light[::-1], 20)
    assert one.max() > 50.0
    assert np.allclose(one, other[::-1])


def test_no_readout_light_is_invented() -> None:
    """Without it, and with light spread evenly instead, the estimate is 0."""

    rng = np.random.default_rng(5)
    light = _profile() * _rate()[None, :] * 500.0
    noise = rng.normal(0.0, 1.0, light.shape)
    for stray in (0.0, 5.0):
        estimate = optics.estimate_readout_light(light + stray + noise, 20)
        assert not np.any(estimate), (stray, np.abs(estimate).max())
        assert not optics.readout_light_suspected(light + stray + noise), stray
    assert not optics.readout_light_suspected(light + 100.0 + noise)
    # nor for a wide trace that the edge of the image cuts at half its height
    rows = np.arange(ROWS)[:, None]
    wide = 40.0 * np.exp(-0.5 * ((rows - 10.0) / 9.0) ** 2) + noise
    assert not optics.readout_light_suspected(wide)
    assert not optics.readout_light_suspected(wide[::-1])
    # nor for a trace at the very end of the image, also where every row
    # holds as much light in addition, nor for noise alone
    for center in (0.0, 1.0, 3.0, 5.0):
        for sigma in (1.0, 3.0, 8.0):
            trace = 40.0 * np.exp(-0.5 * ((rows - center) / sigma) ** 2) + noise
            for n_rows in (ROWS, 32):
                for even in (0.0, 40.0, 150.0):
                    for image in (trace[:n_rows], trace[:n_rows][::-1]):
                        assert not optics.readout_light_suspected(image + even), (
                            center, sigma, n_rows, even)
    for _ in range(300):
        assert not optics.readout_light_suspected(rng.normal(size=(48, 60)))


def test_lit_rows_at_the_edge_are_not_taken_for_readout_light() -> None:
    """A wide trace there looks like a narrow one with such light behind it."""

    rng = np.random.default_rng(6)
    rate = 40.0 + 30.0 * np.sin(np.arange(64) / 9.0)
    for n_rows, widths in ((30, (15, 21)), (64, (21, 41)), (100, (29, 41))):
        rows = np.arange(n_rows)[:, None]
        half_width = min(20, (n_rows - 1) // 3)
        for width in widths:
            for first in (0, 1, n_rows - width - 1, n_rows - width):
                light = rate * ((rows >= first) & (rows < first + width))
                light = light + rng.normal(0.0, 0.5, light.shape)
                estimate = optics.estimate_readout_light(light, half_width)
                assert not np.any(estimate), (n_rows, width, first)


def test_readout_light_that_cannot_be_measured_gives_a_warning() -> None:
    """In a short image, rows binned or not, wherever the lit rows lie."""

    closed, opened, _ = _stacks(500)
    shorter = [stack[:, :44] for stack in (closed, opened)]
    before = np.repeat(closed[::-1, 40:60], 2, axis=1)
    farther = [np.concatenate([before, stack], axis=1)[:, :84]
               for stack in (closed, opened)]
    binned = [stack.reshape(FRAMES, ROWS // 4, 4, COLUMNS).sum(axis=2)
              for stack in (closed, opened)]
    for pair in (shorter, farther, binned):
        for turned in (pair, [stack[:, ::-1] for stack in pair]):
            fitted = ImageCalibrator.fit(*turned)._calibration
            left = fitted.background_adu - fitted.dark_master_adu
            assert not np.any(left), turned[0].shape
            said = _warnings_from(ImageCalibrator.fit, *turned)
            assert "collected during the readout" in said, turned[0].shape
    # not where it could be measured, nor where there is none
    assert "during the readout" not in _warnings_from(
        ImageCalibrator.fit, closed, opened)
    without = opened - _readout_light()[None].astype(np.float32)
    for part in (slice(None), slice(44), slice(18, None)):
        for stray in (0.0, 5.0):
            said = _warnings_from(
                ImageCalibrator.fit, closed[:, part], without[:, part] + stray)
            assert "during the readout" not in said, (part, stray)


def test_clean_frames_stay_unchanged_where_the_lit_rows_are_read_late() -> None:
    """Most rows then hold no light from the readout, but the lit ones do."""

    rng = np.random.default_rng(8)

    def read_late(frames: np.ndarray) -> np.ndarray:
        before = rng.normal(DARK_LEVEL, READ_SIGMA, (FRAMES, 90, COLUMNS))
        return np.concatenate([before.astype(np.float32), frames], axis=1)

    series = {ms: tuple(map(read_late, pair)) for ms, pair in _series().items()}
    for options in ({}, {"exposure_series": series}):
        fitted = ImageCalibrator.fit(*series[100], **options)
        for index in range(8):
            frame = series[100][1][index]
            changed = np.count_nonzero(fitted.correct(frame) != frame)
            assert changed == 0, (len(options), index, changed)


def test_a_map_of_zeros_counts_as_not_measured() -> None:
    closed, opened, _ = _stacks(100)
    given = ImageCalibrator.fit(closed, opened, np.zeros((ROWS, COLUMNS)))
    left_out = _calibration(100, False)
    assert np.array_equal(
        given._calibration.background_adu, left_out.background_adu
    )
    assert np.array_equal(
        given._calibration.model.profile, left_out.model.profile
    )


def test_the_background_is_the_intercept_of_the_weighted_line() -> None:
    """Weights 1/t^2, as in Table S1, in whatever order the exposures come."""

    time = np.asarray(EXPOSURES, dtype=float)
    level = np.array([160.0, 320.0, 1100.0])
    dark = np.full((5, ROWS, 8), DARK_LEVEL)
    series = {ms: (dark, dark + value) for ms, value in zip(EXPOSURES, level)}
    # numpy's weights are applied to the residuals, so they enter squared
    expected = np.polyfit(time, level, 1, w=1.0 / time)[1]
    for given in (series, dict(reversed(series.items()))):
        background, longest = cal._fit_exposure_series(given)
        assert np.allclose(background, expected), background[0, 0]
        assert np.allclose(longest, level[-1] - expected), longest[0, 0]


def test_a_pixel_is_fitted_without_the_exposures_that_saturate_it() -> None:
    """The strongest band is cut off at the longest exposure."""

    top = 2500.0
    series = {
        ms: (closed, np.minimum(opened, top))
        for ms, (closed, opened) in _series().items()
    }
    cut = np.median(_stacks(2000)[1], axis=0) > top
    assert np.count_nonzero(cut) > 50
    truth = _readout_light()[cut]
    aware = fit_instrument_background(series, saturation_adu=top)[cut]
    unaware = fit_instrument_background(series)[cut]
    assert abs(np.mean(aware - truth)) < 3.0, np.mean(aware - truth)
    assert np.mean(unaware - truth) > 15.0, np.mean(unaware - truth)
    fitted = ImageCalibrator.fit(
        *series[500], exposure_series=series, saturation_adu=top)
    background = fitted._calibration.background_adu
    assert np.allclose(
        (background - fitted._calibration.dark_master_adu)[cut], aware)
    # with two exposures nothing is left to fit those pixels with
    for given, expected in ((series, False), ({500: series[500],
                                               2000: series[2000]}, True)):
        said = _warnings_from(
            fit_instrument_background, given, saturation_adu=top)
        assert ("nearly saturated" in said) == expected, said


def test_a_drifting_offset_of_the_frames_changes_nothing() -> None:
    closed, opened, planted = _stacks(500)
    drift = np.random.default_rng(3).uniform(-60.0, 60.0, (FRAMES, 1, 1))
    dark = np.median(closed, axis=0)
    steady, drifting = (
        cal._average_light(
            "open", frames, dark, maximum_frames=None, offset_stride=8)
        for frames in (opened, opened + drift)
    )
    assert np.std(drifting - steady) < 0.05, np.std(drifting - steady)
    result = ImageCalibrator.fit(closed + drift, opened)._calibration
    assert result.n_dark_events == planted, result.n_dark_events
    variance = np.median(result.dark_variance_adu2)
    expected = np.median(_calibration(500, False).dark_variance_adu2)
    assert abs(variance / expected - 1.0) < 0.05, variance / expected


def test_the_profile_is_corrected_where_a_column_holds_enough_light() -> None:
    """Step 4: by what the model leaves unexplained in the sample frames."""

    rows = np.arange(ROWS, dtype=float)[:, None]
    original = cal._profile_residual
    profiles = []
    try:
        for tilt in (0.0, 0.1):
            cal._profile_residual = lambda frames, background, model, **_: (
                tilt * np.asarray(model.profile) * (rows - CENTER) / 2.2
            )
            fitted = ImageCalibrator.fit(
                *_stacks(100)[:2], exposure_series=_series())
            profiles.append(np.asarray(fitted._calibration.model.profile))
    finally:
        cal._profile_residual = original
    moved = np.abs(profiles[1] - profiles[0]).sum(axis=0)
    assert moved[25:35].min() > 0.02, moved[25:35]
    assert moved[108:132].max() < 1.0e-6, moved[108:132]


def test_the_largest_event_of_any_exposure_sets_the_limit() -> None:
    series = _series()
    closed = series[2000][0].copy()
    closed[20, 60:64, 200:205] += 900.0
    series[2000] = (closed, series[2000][1])
    fitted = ImageCalibrator.fit(*_stacks(100)[:2], exposure_series=series)
    prior = fitted._calibration.model.particle_prior
    assert prior.maximum_event_pixels >= 20, prior.maximum_event_pixels
    alone = _calibration(100, False).model.particle_prior
    assert alone.maximum_event_pixels == 6


def test_a_stack_given_twice_counts_once() -> None:
    """As a copy, as tables, and where one of the two ends earlier."""

    closed, opened, _ = _stacks(100)
    planted = sum(_stacks(ms)[2] for ms in EXPOSURES)
    tables = {ms: tuple(map(_Table, pair)) for ms, pair in _series().items()}
    # the frames left out hold three of the six events
    ends_earlier = closed[:3]
    for dark, sample, series in (
        (closed.copy(), opened, _series()),
        (*tables[100], tables),
        (ends_earlier, opened, _series()),
        (closed, opened, {**_series(), 100: (ends_earlier, opened)}),
    ):
        fitted = ImageCalibrator.fit(dark, sample, exposure_series=series)
        found = fitted._calibration.n_dark_events
        assert found == planted, (type(dark), found, planted)


def test_a_series_of_other_detector_columns_is_refused() -> None:
    tables = {ms: tuple(map(_Table, pair)) for ms, pair in _series().items()}
    tables[2000] = tuple(_Table(stack, 7) for stack in _stacks(2000)[:2])
    try:
        ImageCalibrator.fit(*tables[100], exposure_series=tables)
    except ValueError as error:
        assert "detector columns must match" in str(error), error
    else:
        raise AssertionError("other detector columns were accepted")


def test_events_of_all_exposures_are_pooled_but_not_their_rate() -> None:
    """How often a pixel is hit is measured at the exposure in use."""

    settings = cal._DarkSettings(
        mad_to_sigma=1.4826, pilot_frames=31, offset_stride=8,
        variance_clip_sigma=6.0, minimum_sigma_adu=0.5,
        saturation_adu=65535.0, seed_sigma=8.0, growth_sigma=3.0,
        ceiling_adu=65000.0)
    stack = cal._measure_dark_stack("dark", _stacks(100)[0], settings)
    own = np.bincount(stack.events.row, minlength=ROWS).sum() / (
        FRAMES * ROWS * COLUMNS)
    series = _series()
    for ms in (500, 2000):
        series[ms] = (series[ms][0][:8], series[ms][1])
    fitted = ImageCalibrator.fit(*_stacks(100)[:2], exposure_series=series)
    pooled = fitted._calibration.model.particle_prior
    # the events per frame of all three together would give twice the rate
    ratio = np.mean(pooled.row_probability) / own
    assert abs(ratio - 1.0) < 0.3, ratio
    alone = _calibration(100, False).model.particle_prior
    assert not np.array_equal(
        pooled.amplitude_scales_adu, alone.amplitude_scales_adu
    )
    # the pixels directly beside hit ones are pooled too, and one average event
    # of the article is added
    events = [
        cal._measure_dark_stack("dark", closed, settings).events
        for closed, _ in series.values()
    ]
    places = sum(each.places.sum(axis=0) for each in events)
    beside = np.concatenate([each.beside for each in events])
    charge = np.concatenate([each.charge_adu for each in events])
    assert np.count_nonzero(beside > 1) > 100
    for case, charges, own_places, share, mean in (
        (0, charge[beside == 1], 11.0, 0.12, 964.0),
        (1, charge[beside > 1], 9.0, 0.72, 1799.0),
    ):
        hits = own_places * share + len(charges)
        assert np.isclose(
            pooled.neighbor_probability[case], hits / (own_places + places[case])
        )
        assert np.isclose(
            pooled.neighbor_mean_charge_adu[case],
            (own_places * share * mean + charges.sum()) / hits,
        )


def _warnings_from(function, *arguments, **options) -> str:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        function(*arguments, **options)
    # every warning names the line that called the package
    assert all(w.filename == __file__ for w in caught)
    return " | ".join(str(w.message) for w in caught)


def test_a_calibration_with_few_events_says_so() -> None:
    closed, opened, planted = _stacks(500)
    said = _warnings_from(ImageCalibrator.fit, closed, opened)
    assert f"hold {planted} particle events" in said, said
    assert "lit rows" not in said, said
    more = closed.copy()
    for frame in range(FRAMES):
        for row in range(6, ROWS - 4, 12):
            # beside, never on, an event that is already there
            column = 3 + (17 * frame + 5 * row) % (COLUMNS - 8)
            box = np.s_[frame, row - 2 : row + 4, column - 3 : column + 5]
            if closed[box].max() < DARK_LEVEL + 100.0:
                more[frame, row : row + 2, column : column + 2] += 700.0
    assert not _warnings_from(ImageCalibrator.fit, more, opened)


def test_images_without_clearly_lit_rows_give_a_warning() -> None:
    """Such as light on all rows, which neither sample nor readout explains,
    or a series whose pairs are the wrong way round."""

    closed, opened, _ = _stacks(100)
    for stray, expected in ((0.0, False), (60.0, True)):
        said = _warnings_from(
            calibrate_image, closed, opened + stray, np.zeros((ROWS, COLUMNS)),
            trace_half_width_rows=8)
        assert ("no clearly lit rows" in said) == expected, (stray, said)
    for step in (1, -1):
        series = {ms: pair[::step] for ms, pair in _series().items()}
        for rows in (None, CENTER):
            said = _warnings_from(
                ImageCalibrator.fit, closed, opened, exposure_series=series,
                trace_center_rows=rows)
            assert ("order (closed_shutter" in said) == (step < 0), said


def test_light_that_grows_with_the_exposure_gives_a_warning() -> None:
    """Where it lies on all rows, and some columns hold little other light."""

    rng = np.random.default_rng(4)
    shape = (FRAMES, ROWS, COLUMNS)
    dim_columns = DIM.stop - DIM.start
    brightness = np.full(COLUMNS, 0.8)
    brightness[DIM] = 1.0
    for per_second, frames, least, most, adu in (
        (0.0, FRAMES, 0, 0, None),
        (20.0, FRAMES, 0, 0, None),
        # those at the edges of the dim stretch share the light of the others
        (60.0, FRAMES, 30, dim_columns, 30.0),
        # beside so much light, all but the brightest columns hold little
        (2000.0, 5, dim_columns, COLUMNS - 20, 800.0),
    ):
        series = {}
        for ms, (closed, opened) in _series().items():
            light = per_second * ms / 1000.0 * brightness
            shot = rng.normal(0.0, 1.0, shape) * np.sqrt(light / 0.7)
            series[ms] = closed, (opened + light + shot)[:frames]
        closed, opened = series[500]
        said = _warnings_from(
            ImageCalibrator.fit, closed, opened, exposure_series=series)
        assert ("room light" in said) == (adu is not None), (per_second, said)
        if adu is not None:
            named, level = (
                int(said.split(after)[0].split()[-1])
                for after in (" weakly lit columns", " ADU per pixel of light"))
            assert least <= named <= most, said
            assert abs(level / adu - 1.0) < 0.1, said
        # with one exposure it counts in the noise, and there is no warning
        said = _warnings_from(
            ImageCalibrator.fit, closed, opened - _readout_light())
        assert "room light" not in said, (per_second, said)


def test_an_offset_between_stacks_is_not_taken_for_light() -> None:
    """Over all rows it is more than the light of the sample."""

    series = _series()
    closed, opened, _ = _stacks(100)
    offset = 1.2 * np.median(_rate()) * 2000.0 / ROWS
    series[2000] = (series[2000][0] + offset, series[2000][1])
    said = _warnings_from(
        ImageCalibrator.fit, closed, opened, exposure_series=series)
    assert "lit rows" not in said, said


def test_given_rows_without_light_give_a_warning() -> None:
    """As from two images subtracted in the wrong order, or rows counted from
    the other end of the images."""

    average = {ms: _stacks(ms)[1].mean(axis=0) for ms in (500, 2000)}
    right = locate_trace(average[2000] - average[500])
    wrong = locate_trace(average[500] - average[2000])
    for options in ({}, {"exposure_series": _series()}):
        for rows, expected in (
            (right, False), (right + 2, False), (wrong, True),
            (ROWS - 1 - right, True),
        ):
            said = _warnings_from(
                ImageCalibrator.fit, *_stacks(500)[:2], **options,
                trace_center_rows=rows)
            assert ("given as trace_center_rows" in said) == expected, said
    # also where every row holds the same light in addition
    closed, opened, _ = _stacks(500)
    without = opened - _readout_light()[None].astype(np.float32)
    part = slice(10, 60)
    for even in (100.0, 1000.0):
        for rows, expected in (
            (CENTER - 10, False), (np.full(COLUMNS, 33), True),
        ):
            said = _warnings_from(
                ImageCalibrator.fit, closed[:, part], without[:, part] + even,
                trace_center_rows=rows)
            assert ("given as trace_center_rows" in said) == expected, said


def test_a_blank_does_not_show_that_given_rows_are_wrong() -> None:
    """Where no row stands out, noise alone decides which rows hold most."""

    rng = np.random.default_rng(17)
    given = optics.trace_rows(np.full(60, 20.0), 40, 13)
    for _ in range(100):
        light = 20.0 + rng.normal(size=(40, 60))
        found = optics.trace_rows(
            locate_trace(light, half_width_rows=13), 40, 13)
        said = _warnings_from(
            cal._check_lit_rows, light, found, given,
            from_series=False, readout_light_left=False)
        assert "given as trace_center_rows" not in said, said


class _Store:
    """An image stack on disk: a shape, a type, and frames read on request."""

    def __init__(self, frames: np.ndarray) -> None:
        self._frames = frames
        self.shape = frames.shape
        self.dtype = frames.dtype
        self.most_read_at_once = 0

    def __getitem__(self, index):
        result = self._frames[index]
        read = result.shape[0] if result.ndim == 3 else 1
        self.most_read_at_once = max(self.most_read_at_once, read)
        return result


def test_stacks_on_disk_are_read_in_pieces_and_give_the_same() -> None:
    stores = {ms: tuple(map(_Store, pair)) for ms, pair in _series().items()}
    result = ImageCalibrator.fit(
        stores[500][0], stores[500][1], exposure_series=stores
    )._calibration
    expected = _calibration(500, True)
    for name in ("background_adu", "dark_variance_adu2", "trace_center_rows"):
        assert np.array_equal(getattr(result, name), getattr(expected, name))
    assert np.array_equal(result.model.profile, expected.model.profile)
    # the dark stack at the exposure in use is not counted twice
    assert result.n_dark_events == expected.n_dark_events
    for closed, _ in stores.values():
        assert closed.most_read_at_once < FRAMES, closed.most_read_at_once


def test_the_outermost_rows_are_never_lit_rows() -> None:
    mask = optics.trace_rows(np.array([0, 5, 9]), 10, 3)
    assert not mask[0].any() and not mask[-1].any()
    assert np.flatnonzero(mask[:, 1]).tolist() == [2, 3, 4, 5, 6, 7, 8]


def test_given_center_rows_are_used_and_checked() -> None:
    closed, opened, _ = _stacks(500)
    nothing = np.zeros((ROWS, COLUMNS))
    result = calibrate_image(
        closed, opened, nothing, trace_center_rows=CENTER
    )
    assert np.array_equal(result.trace_center_rows, np.rint(CENTER))
    # as in the article: these rows, and all else from a series
    elsewhere = np.rint(CENTER) + 2.0
    result = ImageCalibrator.fit(
        closed, opened, exposure_series=_series(),
        trace_center_rows=elsewhere)._calibration
    assert np.array_equal(result.trace_center_rows, elsewhere)
    expected = _calibration(500, True)
    assert result.n_dark_events == expected.n_dark_events
    assert np.array_equal(result.background_adu, expected.background_adu)
    for bad in (CENTER[:-1], CENTER - 40.0, CENTER * np.nan):
        try:
            calibrate_image(closed, opened, nothing, trace_center_rows=bad)
        except ValueError:
            continue
        raise AssertionError("bad center rows were accepted")


def test_locate_trace_follows_the_tilt() -> None:
    light = _stacks(2000)[1] - _stacks(500)[1]
    center = locate_trace(np.median(light, axis=0))
    assert np.abs(center - CENTER).max() <= 1.5


def test_a_narrow_detector_region_keeps_rows_outside_the_trace() -> None:
    rows = slice(8, 34)
    closed, opened, _ = _stacks(500)
    result = ImageCalibrator.fit(closed[:, rows], opened[:, rows])._calibration
    lit = np.asarray(result.model.profile) > 0.0
    assert result.model.valid_columns.all()
    assert (~lit).sum(axis=0).min() >= 8


def test_the_lit_rows_are_found_in_a_region_of_few_columns() -> None:
    light = 50.0 * _profile()
    for columns in (1, 8, 30, 45):
        rows = locate_trace(light[:, :columns])
        assert np.all(np.abs(rows - CENTER[:columns]) <= 1.5), columns


def test_light_in_closed_shutter_frames_gives_a_warning() -> None:
    """In the stack at the exposure in use, and in one of the others."""

    closed, opened, _ = _stacks(500)
    other = _stacks(100)[0][:20]
    lit, large = np.zeros_like(closed), np.zeros_like(closed)
    # not among the frames that are read first
    lit[[14, 17], 10:50, 20:60] = 60.0
    # an event as large as the largest of the article
    large[16, 40:52, 100:122] = 900.0

    def said(own_dark: np.ndarray, other_dark: np.ndarray) -> str:
        return _warnings_from(
            calibrate_image, own_dark, opened, np.zeros((ROWS, COLUMNS)),
            other_dark_frames_adu=[other_dark])

    assert "probably light" not in said(closed + large, other)
    for stack, message in (
        (f"{FRAMES} frames of the closed-shutter stack at the exposure in use",
         said(closed + lit, other)),
        ("20 frames of closed-shutter stack 1 of the other exposures",
         said(closed, other + lit[:20])),
    ):
        expected = f"probably light, lie in 2 of the {stack}, first in frame 14 ("
        assert expected in message, message


def test_a_running_median_wider_than_its_line_is_right() -> None:
    """SciPy 1.15 gives zeros where half the width exceeds the line."""

    values = np.random.default_rng(3).normal(size=30)
    for width in (3, 4, 9, 51, 101):
        beyond = width // 2
        line = np.pad(values, beyond, mode="edge")
        expected = [np.sort(line[i : i + width])[beyond] for i in range(30)]
        assert np.array_equal(running_median(values, width), expected), width


def test_fit_uses_the_settings_of_the_article() -> None:
    """The limits near saturation follow the saturation of the camera."""

    closed, opened, _ = _stacks(500)
    seen = {}
    original = workflow.calibrate_image

    def recorded(*arguments, **options):
        seen.update(options)
        return original(*arguments, **options)

    workflow.calibrate_image = recorded
    try:
        fitted = ImageCalibrator.fit(closed, opened)
        assert seen["trace_half_width_rows"] == 20
        assert seen["charge_ceiling_adu"] == 65000.0
        assert fitted._config == ImageConfig()
        fitted = ImageCalibrator.fit(closed, opened, saturation_adu=16383.0)
    finally:
        workflow.calibrate_image = original
    assert abs(fitted._config.maximum_peak_raw_adu - 15000.0) < 1.0
    assert abs(seen["charge_ceiling_adu"] - 16249.0) < 1.0


def test_an_event_on_the_lit_rows_is_removed() -> None:
    fitted = ImageCalibrator.fit(
        *_stacks(500)[:2], exposure_series=_series()
    )
    frame = np.asarray(_stacks(500)[1][7], dtype=float)
    _, clean = fitted.correct(frame, return_info=True)
    row, column = int(round(CENTER[60])), 60
    hit = frame.copy()
    hit[row, column - 1 : column + 2] += (400.0, 3000.0, 400.0)
    hit[row + 1, column] += 35.0
    _, info = fitted.correct(hit, return_info=True)
    error = info.extracted_spectrum_adu - clean.extracted_spectrum_adu
    assert np.abs(error[55:66]).max() < 60.0, error[55:66]
    changed = info.corrected_mask
    assert changed[row, column - 1 : column + 2].all()
    assert not changed[:, 80:].any()


def test_a_calibrator_saved_by_an_earlier_version_still_works() -> None:
    """Without the names that came later, it gets the values of the article.

    Or it holds one share and one mean charge, for all pixels beside an event.
    """

    closed, opened, _ = _stacks(500)
    row = int(round(CENTER[60]))
    frame = np.array(opened[7], dtype=float)
    frame[row, 59:62] += (30.0, 3000.0, 30.0)
    fitted = ImageCalibrator.fit(closed, opened)
    model = fitted._calibration.model
    results = [fitted.correct(frame)]
    for saved, meaning in (
        ({}, ((0.12, 0.72), (964.0, 1799.0))),
        (
            dict(neighbor_probability=0.39, neighbor_mean_charge_adu=1662.0),
            ((0.39, 0.39), (1662.0, 1662.0)),
        ),
    ):
        prior = dataclasses.replace(
            model.particle_prior,
            neighbor_probability=meaning[0], neighbor_mean_charge_adu=meaning[1])
        expected = clean_image(
            frame, fitted._calibration.background_adu,
            dataclasses.replace(model, particle_prior=prior))
        earlier = pickle.loads(pickle.dumps(fitted))
        for part in (earlier._calibration.model.particle_prior, earlier._config):
            for name in list(vars(part)):
                if name.startswith("neighbor_"):
                    del vars(part)[name]
        vars(earlier._calibration.model.particle_prior).update(saved)
        loaded = pickle.loads(pickle.dumps(earlier))
        corrected, info = loaded.correct(frame, return_info=True)
        assert info.corrected_mask[:, 60].any()
        assert np.array_equal(corrected, expected), saved
        results.append(corrected)
    # the three sets of values do not give the same result
    for index, one in enumerate(results):
        assert not any(np.array_equal(one, other) for other in results[:index])


def main() -> int:
    tests = [value for name, value in sorted(globals().items())
             if name.startswith("test_") and callable(value)]
    failed = 0
    for test in tests:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                test()
            print("PASS  %s" % test.__name__)
        except Exception as error:  # noqa: BLE001 - a test runner reports all
            failed += 1
            print("FAIL  %s" % test.__name__)
            line = traceback.format_exc().strip().splitlines()[-1]
            print("      %s" % line[:300])
    print("\n%d/%d passed" % (len(tests) - failed, len(tests)))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
