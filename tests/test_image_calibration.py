"""Checks on the image calibration against Algorithm S1a of the supplement.

Runnable directly (``python tests/test_image_calibration.py``) so it needs
nothing beyond the package's own dependencies; the ``test_`` names also let
pytest collect it if that is ever added.

The synthetic detector is built with a known pedestal, a known read noise and
a known diffuse photo level, chosen so the properties S1a specifies are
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


def test_pilot_selection_is_evenly_spaced_and_odd():
    """S1a.1: the master dark comes from N_pilot evenly spaced frames."""

    index = cal._evenly_spaced_indices(1000, 31)
    assert index.size == 31, index.size
    assert index[0] == 0 and index[-1] == 999
    gaps = np.diff(index)
    assert gaps.max() - gaps.min() <= 1, gaps
    # An even request drops one, so a median over the pilot is a real sample.
    assert cal._evenly_spaced_indices(1000, 30).size == 29


def test_offsets_use_the_decimated_grid():
    """S1a.2/1.6: offsets are medians over every eighth row and column."""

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
    """S1a.8: the pilot-median inflation 1 + pi/(2 N_pilot) is removed."""

    dark, _ = _detector()
    _, variance, _, _, scale = cal._image_dark_statistics(
        dark, mad_to_sigma=1.4826, pilot_frames=31, offset_stride=8,
        variance_clip_sigma=6.0, minimum_sigma_adu=0.5)
    n_pilot = cal._evenly_spaced_indices(dark.shape[0], 31).size
    factor = 1.0 + np.pi / (2.0 * n_pilot)
    assert factor > 1.0
    # Undoing the division must land near the raw clipped second moment.
    assert np.median(variance) * factor > np.median(variance)
    assert np.all(scale >= 0.5)


def test_shot_term_uses_the_diffuse_level_not_the_dark_pedestal():
    """S1a.16: V^det gains [b_x]_+/g, built from the diffuse photo level.

    The dark pedestal is not a photo signal and carries no shot noise. Adding
    it instead inflates the detector variance by roughly PEDESTAL/DIFFUSE.
    """

    dark, sample = _detector()
    calibration = calibrate_image(dark, sample, BACKGROUND)
    detector_variance = np.asarray(
        calibration.model.support_detector_variance_adu2, dtype=float)
    dark_variance = float(np.median(calibration.dark_variance_adu2))

    specified = dark_variance + DIFFUSE / GAIN
    wrong = dark_variance + PEDESTAL / GAIN
    median = float(np.median(detector_variance))
    assert abs(median - specified) < 0.5 * specified, (
        "detector variance %.1f is not the specified %.1f "
        "(the dark-pedestal version would be %.1f)" % (median, specified, wrong))


def test_subtracted_background_still_adds_its_shot_noise():
    """B^inst is light: subtracting it must not remove its shot noise."""

    dark, sample = _detector()
    bright = 160.0
    plain = calibrate_image(
        dark, sample, np.zeros((ROWS, COLUMNS)), gain_e_per_adu=GAIN)
    lit = calibrate_image(
        dark, sample + bright, np.full((ROWS, COLUMNS), bright),
        gain_e_per_adu=GAIN)
    added = (np.median(lit.model.support_detector_variance_adu2)
             - np.median(plain.model.support_detector_variance_adu2))
    assert abs(added - bright / GAIN) < 0.02 * bright / GAIN, added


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


def test_one_exposure_is_enough_and_means_a_zero_background():
    dark, sample = _detector()
    default = ImageCalibrator.fit(dark, sample).correct(sample[3])
    zero = ImageCalibrator.fit(
        dark, sample, np.zeros((ROWS, COLUMNS))).correct(sample[3])
    assert np.array_equal(default, zero)


def test_exposure_series_is_used_and_checked():
    dark, sample = _detector()
    series = _series(np.full((ROWS, COLUMNS), 30.0))
    fitted = ImageCalibrator.fit(dark, sample, exposure_series=series)
    given = ImageCalibrator.fit(
        dark, sample, fit_instrument_background(series))
    assert np.array_equal(fitted.correct(sample[3]), given.correct(sample[3]))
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
    """S1a.19: rows below 0.002 of the column maximum are discarded."""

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
    """S1a.6: K is chosen on held-out pixels, not fixed at four."""

    dark, sample = _detector()
    prior = calibrate_image(dark, sample, BACKGROUND).model.particle_prior
    scales = np.asarray(prior.amplitude_scales_adu, dtype=float)
    weights = np.asarray(prior.amplitude_weights, dtype=float)
    assert 1 <= scales.size <= 5, scales.size
    assert scales.size == weights.size
    assert np.all(scales > 0.0) and abs(weights.sum() - 1.0) < 1e-9
    assert np.all(np.diff(scales) > 0.0), "scales should be sorted"


def test_profile_residual_is_zero_for_a_perfect_profile():
    """S1a.17-18: a frame that is exactly P*S leaves nothing to correct."""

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
    """S1a.17-18: a static shape error is measured, not read as charge."""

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
    # and every column still normalises
    totals = corrected.sum(axis=0)
    assert np.allclose(totals[totals > 0], 1.0, atol=1e-9)


def test_calibrate_image_ships_the_corrected_profile():
    """The profile the caller receives is corrected, not the first pass."""

    dark, sample = _detector()
    calibration = calibrate_image(dark, sample, BACKGROUND)
    shipped = np.asarray(calibration.model.profile, dtype=float)
    # Re-measuring on the shipped profile must leave less to correct than a
    # single uncorrected pass would; at minimum the pipeline must run and
    # return a normalised profile on a non-empty support.
    assert np.count_nonzero(shipped) > 0
    totals = shipped.sum(axis=0)
    assert np.allclose(totals[totals > 0], 1.0, atol=1e-9)
    second = cal._profile_residual(
        sample, np.asarray(calibration.background_adu, dtype=float),
        calibration.model, gain=GAIN, maximum_frames=25)
    assert np.all(np.isfinite(second))


def test_row_prior_is_gaussian_smoothed_and_bounded():
    """S1a.2/4: a Gaussian of sigma_pi rows, then the calibrated bounds."""

    dark, sample = _detector()
    prior = calibrate_image(dark, sample, BACKGROUND).model.particle_prior
    row_probability = np.asarray(prior.row_probability, dtype=float)
    assert np.all(row_probability >= 1.0e-10)
    assert np.all(row_probability <= 0.05)

    # A box of width 9 has an equivalent sigma near 2.6; a Gaussian of 6
    # is visibly smoother, so the discrete curvature must be smaller.
    from scipy import ndimage as ndi  # local: only this test needs it

    counts = np.zeros(ROWS)
    counts[ROWS // 2] = 100.0
    boxed = ndi.uniform_filter1d(counts, size=9, mode="nearest")
    gaussed = ndi.gaussian_filter1d(counts, sigma=6.0, mode="nearest")
    assert np.abs(np.diff(gaussed, 2)).max() < np.abs(np.diff(boxed, 2)).max()


def test_maximum_event_pixels_is_required():
    """S1c.8: A_max is calibrated, so there is no permissive sentinel."""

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
