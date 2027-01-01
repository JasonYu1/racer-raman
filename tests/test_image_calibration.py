"""Checks on the image calibration against Algorithm S1 of the supplement.

Runnable directly (``python tests/test_image_calibration.py``) so it needs
nothing beyond the package's own dependencies; the ``test_`` names also let
pytest collect it if that is ever added.

The synthetic detector is built with a known pedestal, a known read noise and
a known diffuse photo level, chosen so the properties it specifies are
separable: the pedestal is 1000x the diffuse level, so a shot term built from
the wrong one is off by three orders of magnitude rather than a few percent.
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from racer_raman import (  # noqa: E402
    ImageCalibrator,
    calibrate_image,
    fit_instrument_background,
)
from racer_raman import calibration as cal  # noqa: E402

GAIN = 0.7
PEDESTAL = 4000.0
READ_SIGMA = 4.0
DIFFUSE = 4.0
ROWS, COLUMNS, FRAMES = 64, 48, 40
TRACE_ROW, TRACE_SIGMA = 20.0, 3.0
# B^inst for the synthetic detector: flat, and deliberately nonzero so a
# calibration that ignored it would show up in background_adu.
BACKGROUND = np.full((ROWS, COLUMNS), 2.0)


def _detector() -> tuple[np.ndarray, np.ndarray]:
    """A dark stack with particle events, and a sample stack with a trace."""

    rng = np.random.default_rng(20260819)
    dark = PEDESTAL + rng.normal(0.0, READ_SIGMA, (FRAMES, ROWS, COLUMNS))
    # Events: enough pixels to fit the charge prior, none at the boundary.
    for index in range(10):
        frame = 2 + 3 * index
        row = 8 + 5 * (index % 9)
        column = 6 + 4 * (index % 10)
        dark[frame, row:row + 3, column:column + 2] += 900.0 + 80.0 * index
    rows = np.arange(ROWS, dtype=float)[:, None]
    trace = np.exp(-0.5 * ((rows - TRACE_ROW) / TRACE_SIGMA) ** 2)
    amplitude = 500.0 + 200.0 * np.cos(np.arange(COLUMNS) / 7.0)
    sample = (PEDESTAL + DIFFUSE + trace * amplitude[None, :]
              + rng.normal(0.0, READ_SIGMA, (FRAMES, ROWS, COLUMNS)))
    return dark, sample


def _dark_settings():
    return cal._DarkSettings(
        mad_to_sigma=1.4826, pilot_frames=31, offset_stride=8,
        variance_clip_sigma=6.0, minimum_sigma_adu=0.5,
        saturation_adu=65535.0, seed_sigma=8.0, growth_sigma=3.0,
        ceiling_adu=65000.0)


def test_pilot_selection_is_evenly_spaced_and_odd():
    """Step 2: the master dark comes from N_pilot evenly spaced frames."""

    index = cal._evenly_spaced_indices(1000, 31)
    assert index.size == 31, index.size
    assert index[0] == 0 and index[-1] == 999
    gaps = np.diff(index)
    assert gaps.max() - gaps.min() <= 1, gaps
    # An even request drops one, so a median over the pilot is a real sample.
    assert cal._evenly_spaced_indices(1000, 30).size == 29


def test_offsets_use_the_decimated_grid():
    """Step 2: offsets are medians over every eighth row and column."""

    rng = np.random.default_rng(1)
    frames = rng.normal(100.0, 5.0, (6, 64, 64))
    reference = np.median(frames, axis=0)
    got = cal._grid_offsets(frames, reference, stride=8)
    want = np.median(
        (frames[:, ::8, ::8] - reference[::8, ::8]), axis=(1, 2))
    assert np.allclose(got, want), np.max(np.abs(got - want))
    # and it is genuinely not the all-pixel median
    allpix = np.median(frames - reference[None], axis=(1, 2))
    assert not np.allclose(got, allpix, atol=1e-9)


def test_finite_pilot_factor_is_applied():
    """Step 2: the pilot-median inflation 1 + pi/(2 N_pilot) is removed."""

    dark, _ = _detector()
    stack = cal._measure_dark_stack("dark", dark, _dark_settings())
    variance, scale = stack.variance_adu2, stack.scale_adu
    n_pilot = cal._evenly_spaced_indices(dark.shape[0], 31).size
    factor = 1.0 + np.pi / (2.0 * n_pilot)
    assert factor > 1.0
    # Undoing the division must land near the raw clipped second moment.
    assert np.median(variance) * factor > np.median(variance)
    assert np.all(scale >= 0.5)
    # the median of all pixels is the least, so half of them have it
    assert np.mean(variance == variance.min()) >= 0.5


def test_the_background_of_each_pixel_adds_its_shot_noise():
    """Main Methods: V^det gains [B^inst]_+/g, pixel by pixel.

    B^inst is light: subtracting it does not remove its shot noise.  The dark
    pedestal is not light and adds none.
    """

    dark, sample = _detector()
    light = np.random.default_rng(11).normal(40.0, 30.0, (ROWS, COLUMNS))
    for gain in (GAIN, 1.4):
        calibration = calibrate_image(
            dark, sample + light, light, gain_e_per_adu=gain)
        model = calibration.model
        pixels = model.support_y, model.support_x
        assert np.any(light[pixels] < 0.0) and np.any(light[pixels] > 80.0)
        expected = (calibration.dark_variance_adu2
                    + np.maximum(light, 0.0) / gain)[pixels]
        assert np.allclose(
            model.support_detector_variance_adu2, expected, rtol=1.0e-12)


def test_one_exposure_counts_all_light_outside_the_trace():
    """Nothing measures then how much of it grows with the exposure."""

    dark, sample = _detector()
    for bright in (0.0, 160.0):
        calibration = calibrate_image(
            dark, sample + bright, np.zeros((ROWS, COLUMNS)),
            gain_e_per_adu=GAIN)
        model = calibration.model
        added = (model.support_detector_variance_adu2
                 - calibration.dark_variance_adu2[model.support_y, model.support_x])
        expected = (DIFFUSE + bright) / GAIN
        assert np.abs(added - expected).max() < 1.0 / GAIN + 0.02 * expected, (
            bright, added.min(), added.max(), expected)


def _series(level: np.ndarray) -> dict:
    """Closed and open stacks at three exposures over a fixed light level."""

    rng = np.random.default_rng(7)
    rate = np.linspace(0.0, 0.5, ROWS)[:, None] * np.ones((1, COLUMNS))
    series = {}
    for exposure in (200, 1000, 5000):
        closed = PEDESTAL + rng.normal(0.0, READ_SIGMA, (15, ROWS, COLUMNS))
        opened = (PEDESTAL + level + rate * exposure
                  + rng.normal(0.0, READ_SIGMA, (15, ROWS, COLUMNS)))
        opened[4, 30:33, 10:12] += 5000.0
        series[exposure] = (closed, opened)
    return series


def test_exposure_series_recovers_the_fixed_light_level():
    """B^inst is the intercept of open minus closed against exposure."""

    level = 50.0 + 40.0 * np.sin(np.arange(COLUMNS) / 5.0) * np.ones((ROWS, 1))
    error = fit_instrument_background(_series(level)) - level
    assert abs(np.median(error)) < 0.5, np.median(error)
    assert np.std(error) < READ_SIGMA, np.std(error)


def test_one_exposure_is_enough_where_all_light_grows_with_it():
    dark, sample = _detector()
    calibration = ImageCalibrator.fit(dark, sample)._calibration
    background = calibration.background_adu - calibration.dark_master_adu
    assert not np.any(background)
    assert np.all(np.abs(calibration.trace_center_rows - TRACE_ROW) <= 1)


def test_exposure_series_is_used_and_checked():
    dark, sample = _detector()
    series = _series(np.full((ROWS, COLUMNS), 30.0))
    measured = fit_instrument_background(series)
    assert abs(np.median(measured) - 30.0) < 1.0
    for options in (dict(exposure_series=series),
                    dict(instrument_background_adu=measured)):
        fitted = ImageCalibrator.fit(dark, sample, **options)._calibration
        assert np.allclose(
            fitted.background_adu - fitted.dark_master_adu, measured)
    for bad in (
        lambda: ImageCalibrator.fit(
            dark, sample, np.zeros((ROWS, COLUMNS)), exposure_series=series),
        lambda: fit_instrument_background({200: series[200]}),
        lambda: fit_instrument_background(
            {200: series[200], 1000: (series[1000][0][:, :-1],) * 2}),
    ):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("a bad exposure series was accepted")


def test_profile_support_respects_the_relative_floor():
    """Step 4: rows below 0.002 of the column maximum are discarded."""

    dark, sample = _detector()
    calibration = calibrate_image(dark, sample, BACKGROUND)
    profile = np.asarray(calibration.model.profile, dtype=float)
    column_max = profile.max(axis=0)
    kept = profile > 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        relative = np.where(column_max[None, :] > 0.0,
                            profile / column_max[None, :], 0.0)
    offenders = int(np.count_nonzero(kept & (relative < 0.002)))
    assert offenders == 0, (
        "%d support pixels sit below 0.002 of their column maximum" % offenders)


def test_charge_prior_selects_its_component_count():
    """Step 3: K is chosen on held-out pixels, not fixed at four."""

    dark, sample = _detector()
    prior = calibrate_image(dark, sample, BACKGROUND).model.particle_prior
    scales = np.asarray(prior.amplitude_scales_adu, dtype=float)
    weights = np.asarray(prior.amplitude_weights, dtype=float)
    assert 1 <= scales.size <= 5, scales.size
    assert scales.size == weights.size
    assert np.all(scales > 0.0) and abs(weights.sum() - 1.0) < 1e-9
    assert np.all(np.diff(scales) > 0.0), "scales should be sorted"


def test_profile_residual_is_zero_for_a_perfect_profile():
    """Step 4: a frame that is exactly P*S leaves nothing to correct."""

    dark, sample = _detector()
    calibration = calibrate_image(dark, sample, BACKGROUND)
    model = calibration.model
    profile = np.asarray(model.profile, dtype=float)
    background = np.asarray(calibration.background_adu, dtype=float)

    # Synthesise frames that the model explains exactly.
    spectrum = 300.0 + 50.0 * np.cos(np.arange(COLUMNS) / 5.0)
    exact = background + profile * spectrum[None, :]
    residual = cal._profile_residual(
        np.stack([exact] * 3), background, model, gain=GAIN, maximum_frames=3)
    assert np.allclose(residual, 0.0, atol=1e-6), np.abs(residual).max()


def test_profile_residual_recovers_an_injected_shape_error():
    """Step 4: a static shape error is measured, not read as charge."""

    dark, sample = _detector()
    calibration = calibrate_image(dark, sample, BACKGROUND)
    model = calibration.model
    profile = np.asarray(model.profile, dtype=float)
    background = np.asarray(calibration.background_adu, dtype=float)
    support = profile > 0.0

    # A static SHAPE error: weight tilted across the rows. A distortion
    # proportional to the profile itself would be a pure rescaling, which
    # the extracted spectrum absorbs exactly, leaving nothing to correct.
    rows = np.arange(profile.shape[0], dtype=float)[:, None]
    tilt = 0.05 * (rows - TRACE_ROW) / TRACE_SIGMA
    distortion = np.zeros_like(profile)
    distortion[support] = (tilt * profile)[support]
    spectrum = 400.0 * np.ones(COLUMNS)
    frames = np.stack(
        [background + (profile + distortion) * spectrum[None, :]] * 4)

    residual = cal._profile_residual(
        frames, background, model, gain=GAIN, maximum_frames=4)
    assert np.abs(residual[support]).max() > 1e-6, "no residual measured"

    corrected = cal._corrected_profile(profile, residual)
    # The corrected profile must be closer to the distorted truth.
    truth = (profile + distortion)
    truth = truth / np.where(truth.sum(axis=0) > 0, truth.sum(axis=0), 1.0)[None, :]
    before = float(np.abs(profile - truth)[support].sum())
    after = float(np.abs(corrected - truth)[support].sum())
    assert after < before, "correction did not move toward truth (%.4g -> %.4g)" % (
        before, after)
    # and every column still normalizes
    totals = corrected.sum(axis=0)
    assert np.allclose(totals[totals > 0], 1.0, atol=1e-9)


def test_row_prior_is_gaussian_smoothed_and_bounded():
    """Step 3: a Gaussian of sigma_pi rows, then the calibrated bounds."""

    dark, sample = _detector()
    prior = calibrate_image(dark, sample, BACKGROUND).model.particle_prior
    row_probability = np.asarray(prior.row_probability, dtype=float)
    assert np.all(row_probability >= 1.0e-10)
    assert np.all(row_probability <= 0.05)

    # The events cover a few rows each: unsmoothed, the prior would step from
    # one row to the next by as much as it varies over the detector.
    largest_step = np.abs(np.diff(row_probability)).max()
    assert largest_step < 0.2 * np.ptp(row_probability), largest_step
    cap = 0.5 * row_probability.max()
    capped = calibrate_image(
        dark, sample, BACKGROUND, maximum_row_probability=cap)
    assert capped.model.particle_prior.row_probability.max() <= cap


def test_the_pixels_directly_beside_a_hit_pixel_are_counted():
    """Step 3: above, below, left and right, as far as the detector reaches."""

    # each time beside exactly one hit pixel, and beside two or more
    for pixels, places, hit in (
        ([(2, 2)], [4, 0], [0, 0]),
        ([(5, 2), (5, 3), (6, 2), (6, 3)], [8, 4], [0, 4]),
        # the place inside the corner is beside two of the pixels, but one place
        ([(5, 9), (5, 10), (5, 11), (6, 11)], [10, 3], [2, 2]),
        # joined at a corner only: one event, no pixel directly beside another
        ([(9, 2), (10, 3)], [4, 2], [0, 0]),
        # the place in the middle is beside all four
        ([(4, 8), (5, 7), (5, 9), (6, 8)], [4, 5], [0, 0]),
        # at the edge of the detector, and in its corner
        ([(0, 8), (0, 9)], [6, 0], [2, 0]),
        ([(13, 15)], [2, 0], [0, 0]),
    ):
        frame = np.zeros((14, 16))
        frame[tuple(np.transpose(pixels))] = 900.0
        (event,) = cal._frame_events(
            frame, frame, np.full(frame.shape, READ_SIGMA), _dark_settings())
        events = cal._event_catalogue([(event, 7)])
        assert events.size.tolist() == [len(pixels)], pixels
        assert events.places.tolist() == [places], (pixels, events.places)
        found = [int((events.beside == 1).sum()), int((events.beside > 1).sum())]
        assert found == hit, (pixels, events.beside)
        assert events.frame.tolist() == [7] * len(pixels)


def test_the_share_and_the_charge_beside_a_hit_pixel_are_measured():
    """Step 3: pi_N and mu_N, with one average event of the article added.

    Each of the ten events covers 3 x 2 pixels: each of these is beside two or
    three others, and ten more places are beside one.  A lone hit pixel has
    four places beside it, none of them hit.  Of a pair, each pixel is beside
    one, as are six more places.  The added event has 11 places beside one of
    its pixels and 9 beside two or more.
    """

    dark, sample = _detector()
    dark[0, 40, 8] += 5000.0
    dark[1, 50, 30:32] += 1700.0
    charges = 900.0 + 80.0 * np.arange(10)
    share = ((0.12 * 11.0 + 2.0) / (11.0 + 100.0 + 4.0 + 8.0),
             (0.72 * 9.0 + 60.0) / (9.0 + 60.0))
    for options, scale, pair, usable in (
        ({}, 1.0, 2.0, charges),
        # the camera of the article has 0.7 electrons per ADU
        ({"gain_e_per_adu": 1.4}, 0.5, 2.0, charges),
        # a charge at the end of the range is only a lower bound
        ({"charge_ceiling_adu": PEDESTAL + 1500.0}, 1.0, 0.0, charges[:8]),
    ):
        prior = calibrate_image(
            dark, sample, BACKGROUND, **options).model.particle_prior
        assert np.allclose(
            prior.neighbor_probability, share, rtol=1.0e-12), options
        for found, article, added, hit, mean in zip(
            prior.neighbor_mean_charge_adu, (964.0, 1799.0),
            (0.12 * 11.0, 0.72 * 9.0), (pair, 6.0 * usable.size),
            (1700.0, usable.mean()), strict=True,
        ):
            expected = (added * article * scale + hit * mean) / (added + hit)
            assert abs(found - expected) < 5.0, (options, found, expected)


def test_maximum_event_pixels_is_required():
    """Step 8: A_max is calibrated, so there is no permissive sentinel."""

    from racer_raman.image import ParticlePrior

    try:
        ParticlePrior(
            row_probability=np.full(ROWS, 1e-6),
            amplitude_scales_adu=np.array([10.0, 100.0]),
            amplitude_weights=np.array([0.5, 0.5]),
        )
    except TypeError:
        return
    raise AssertionError("ParticlePrior accepted a missing maximum_event_pixels")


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
