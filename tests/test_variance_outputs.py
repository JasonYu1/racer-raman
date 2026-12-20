"""Checks on the variance each correction reports beside its result.

Runnable directly (``python tests/test_variance_outputs.py``) so it needs
nothing beyond the package's own dependencies; the ``test_`` names also let
pytest collect it if that is ever added.

Row-summed spectra: off bright bands the variance of a returned value is the
measurement variance plus the posterior uncertainty of the particle charge in
that column.  With event probability q, and charge of mean m and variance v
given an event, subtracting an amount e leaves a mean squared error of
q v + q (1 - q) m^2 + (q m - e)^2.  On bright bands the masked-baseline branch
decides by a threshold, so the variance is reported as missing.

Images: the variance belongs to the extracted spectrum and is conditional on
the pixels accepted as particle charge.
"""
from __future__ import annotations

import dataclasses
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from racer_raman import (  # noqa: E402
    CorrectionInfo,
    HybridSpectrumConfig,
    ImageCalibrator,
    build_spectrum_calibration,
    clean_spectrum,
)
from racer_raman import spectrum as sp  # noqa: E402

COLUMNS = 400
LEVEL = 1000.0
NOISE_VARIANCE = 100.0
SPIKE_COLUMN = 200


def _prior():
    rng = np.random.default_rng(11)
    return build_spectrum_calibration(
        rng.exponential(600.0, 2000) + 50.0,
        rng.integers(1, 4, 500),
        events_per_frame=0.5,
        detector_columns=COLUMNS,
        exposure_ms=1000.0,
    )


def _flat_spectrum(spike: float = 900.0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(5)
    values = LEVEL + rng.normal(0.0, np.sqrt(NOISE_VARIANCE), COLUMNS)
    values[SPIKE_COLUMN] += spike
    return values, np.full(COLUMNS, NOISE_VARIANCE)


def _banded_spectrum() -> tuple[np.ndarray, np.ndarray]:
    values, variance = _flat_spectrum()
    columns = np.arange(COLUMNS, dtype=float)
    values = values + 6000.0 * np.exp(-0.5 * ((columns - 90.0) / 12.0) ** 2)
    return values, variance


def test_variance_has_one_value_per_column_and_is_finite_off_bands() -> None:
    values, variance = _flat_spectrum()
    _, details = clean_spectrum(values, variance, _prior(), return_details=True)
    reported = np.asarray(details["variance_adu2"])
    assert reported.shape == values.shape
    assert not np.any(details["band_mask"])
    assert np.all(np.isfinite(reported)) and np.all(reported > 0.0)


def test_spike_is_corrected_and_its_variance_exceeds_the_noise() -> None:
    values, variance = _flat_spectrum()
    cleaned, details = clean_spectrum(values, variance, _prior(),
                                      return_details=True)
    assert cleaned[SPIKE_COLUMN] < values[SPIKE_COLUMN] - 500.0
    untouched = np.asarray(details["bayes_result"]["posterior"]) == 0.0
    assert np.count_nonzero(untouched) > COLUMNS // 2
    reported = np.asarray(details["variance_adu2"])
    # A column the model sees no event in keeps exactly its measurement
    # variance.
    assert np.array_equal(reported[untouched], variance[untouched])


def test_variance_follows_the_posterior_of_the_removed_charge() -> None:
    """Without blending, the reported variance is V + q v + q(1-q) m^2 +
    (q m - e)^2 in every column, corrected or not."""

    values, variance = _flat_spectrum()
    # a second, weak excursion that the model weighs but does not subtract
    values[300] += 45.0
    config = dataclasses.replace(sp._default_hybrid_bayes(), local_blend=False)
    result = sp._bayesian_despike(values, variance, _prior(), config)
    q = np.asarray(result["posterior"])
    m = np.asarray(result["charge_mean_adu"])
    v = np.asarray(result["charge_variance_adu2"])
    e = np.asarray(result["event_model_adu"])
    expected = variance + q * v + q * (1.0 - q) * m**2 + (q * m - e) ** 2
    assert np.allclose(result["variance_adu2"], expected, rtol=1e-12, atol=0.0)
    assert e[SPIKE_COLUMN] > 0.0
    # where nothing was subtracted the charge that may remain is q (v + m^2)
    left = (e == 0.0) & (q > 0.0)
    assert np.any(left)
    assert np.allclose(
        np.asarray(result["variance_adu2"])[left],
        (variance + q * (v + m**2))[left], rtol=1e-12, atol=0.0)
    assert np.all(np.asarray(result["variance_adu2"]) >= variance)


def test_blending_with_the_local_estimate_earns_no_smaller_variance() -> None:
    """A corrected column is averaged with its neighbours, but the reported
    variance stays that of the column's own measurement, never below it."""

    values, variance = _flat_spectrum()
    blended = sp._bayesian_despike(values, variance, _prior(),
                                   sp._default_hybrid_bayes())
    plain = sp._bayesian_despike(
        values, variance, _prior(),
        dataclasses.replace(sp._default_hybrid_bayes(), local_blend=False))
    corrected = np.asarray(blended["event_model_adu"]) > 0.0
    assert corrected[SPIKE_COLUMN]
    assert blended["spectrum"][SPIKE_COLUMN] != plain["spectrum"][SPIKE_COLUMN]
    assert np.array_equal(blended["variance_adu2"], plain["variance_adu2"])
    assert np.all(np.asarray(blended["variance_adu2"])[corrected]
                  > variance[corrected])


def test_variance_is_missing_exactly_on_bright_bands() -> None:
    values, variance = _banded_spectrum()
    _, details = clean_spectrum(values, variance, _prior(), return_details=True)
    band = np.asarray(details["band_mask"], dtype=bool)
    assert np.any(band) and not np.all(band)
    reported = np.asarray(details["variance_adu2"])
    assert np.array_equal(np.isnan(reported), band)

    # with the masked-baseline branch off, every column has a variance
    config = HybridSpectrumConfig(use_masked_baseline_on_bands=False)
    _, plain = clean_spectrum(values, variance, _prior(), config=config,
                              return_details=True)
    assert np.all(np.isfinite(plain["variance_adu2"]))


def test_reporting_a_variance_does_not_change_the_corrected_spectrum() -> None:
    values, variance = _banded_spectrum()
    plain = clean_spectrum(values, variance, _prior())
    detailed, _ = clean_spectrum(values, variance, _prior(), return_details=True)
    assert np.array_equal(plain, detailed)


def test_correction_info_keeps_its_two_argument_form() -> None:
    info = CorrectionInfo(np.zeros(8, dtype=bool), 0.0)
    assert info.variance_adu2 is None and info.extracted_spectrum_adu is None
    assert not info.event_found

    full = CorrectionInfo(np.zeros(8, dtype=bool), 0.0,
                          variance_adu2=np.ones(8),
                          extracted_spectrum_adu=np.arange(8.0))
    assert full.variance_adu2.shape == (8,)
    assert not full.variance_adu2.flags.writeable
    try:
        CorrectionInfo(np.zeros(8, dtype=bool), 0.0,
                       variance_adu2=np.ones((2, 4)))
    except ValueError:
        pass
    else:
        raise AssertionError("a 2-D variance was accepted")


# --- image mode -----------------------------------------------------------
PEDESTAL, READ_SIGMA, DIFFUSE = 4000.0, 4.0, 4.0
ROWS, IMAGE_COLUMNS, FRAMES = 64, 48, 40
TRACE_ROW, TRACE_SIGMA = 20.0, 3.0
EVENT_COLUMN = 24


def _image_stacks() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20260819)
    dark = PEDESTAL + rng.normal(0.0, READ_SIGMA, (FRAMES, ROWS, IMAGE_COLUMNS))
    for index in range(10):
        frame = 2 + 3 * index
        row = 8 + 5 * (index % 9)
        column = 6 + 4 * (index % 10)
        dark[frame, row:row + 3, column:column + 2] += 900.0 + 80.0 * index
    rows = np.arange(ROWS, dtype=float)[:, None]
    trace = np.exp(-0.5 * ((rows - TRACE_ROW) / TRACE_SIGMA) ** 2)
    amplitude = 500.0 + 200.0 * np.cos(np.arange(IMAGE_COLUMNS) / 7.0)
    sample = (PEDESTAL + DIFFUSE + trace * amplitude[None, :]
              + rng.normal(0.0, READ_SIGMA, (FRAMES, ROWS, IMAGE_COLUMNS)))
    return dark, sample


def test_image_info_reports_the_extracted_spectrum_and_its_variance() -> None:
    dark, sample = _image_stacks()
    calibrator = ImageCalibrator.fit(
        dark, sample[1:], np.zeros((ROWS, IMAGE_COLUMNS)))
    clean_frame = sample[0]
    untouched, clean_info = calibrator.correct(clean_frame, return_info=True)
    assert np.array_equal(untouched, clean_frame)
    assert clean_info.variance_adu2.shape == (IMAGE_COLUMNS,)
    assert clean_info.extracted_spectrum_adu.shape == (IMAGE_COLUMNS,)
    measured = np.isfinite(clean_info.variance_adu2)
    assert np.count_nonzero(measured) > IMAGE_COLUMNS // 2
    assert np.all(clean_info.variance_adu2[measured] > 0.0)

    # a compact event on the trace
    hit = clean_frame.copy()
    hit[int(TRACE_ROW) - 1:int(TRACE_ROW) + 1, EVENT_COLUMN] += 1500.0
    corrected, info = calibrator.correct(hit, return_info=True)
    assert info.corrected_mask[:, EVENT_COLUMN].any()
    elsewhere = np.ones(IMAGE_COLUMNS, dtype=bool)
    elsewhere[EVENT_COLUMN - 2:EVENT_COLUMN + 3] = False
    assert np.array_equal(info.variance_adu2[elsewhere],
                          clean_info.variance_adu2[elsewhere])
    # the corrected column is estimated from fewer pixels, or abstained on
    assert info.variance_adu2[EVENT_COLUMN] > clean_info.variance_adu2[EVENT_COLUMN]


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
