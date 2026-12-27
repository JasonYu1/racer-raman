"""Checks on the variance each correction reports beside its result.

Runnable directly (``python tests/test_variance_outputs.py``) so it needs
nothing beyond the package's own dependencies; the ``test_`` names also let
pytest collect it if that is ever added.

Row-summed spectra.  Off bright bands the variance of a returned value is the
measurement variance V plus the uncertainty of the particle charge in that
column.  With event probability q, charge of mean m and variance v given an
event, and an amount e subtracted, that is

    V + q max(v, l^2) + q (1 - q) m^2 + (q m - e)^2,

where l is what is left of the excess once m is removed.  The floor l^2 is
there because the charge posterior runs over a finite library: where the
library is sparse it collapses onto one sample and v goes to zero.  On bright
bands the masked-baseline branch decides by a threshold, so the variance is
reported as missing.

Images.  The variance belongs to the extracted spectrum and is conditional on
the pixels accepted as particle charge.

Several tests spy on the internals to prove their fixture reaches the case
they claim to test (a vetoed probability, a trimmed run, an iteration cap),
so a fixture that goes inert fails loudly instead of passing by default.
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
    SpectrumCalibrator,
    build_spectrum_calibration,
    clean_image,
    clean_spectrum,
)
from racer_raman import spectrum as sp  # noqa: E402

COLUMNS = 400
LEVEL = 1000.0
NOISE_VARIANCE = 100.0
SPIKE_COLUMN = 200


def _prior(samples: np.ndarray | None = None):
    rng = np.random.default_rng(11)
    if samples is None:
        samples = rng.exponential(600.0, 2000) + 50.0
    return build_spectrum_calibration(
        samples,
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


def _expected_variance(result, values, variance) -> np.ndarray:
    """The documented formula, from what the Bayesian branch returns."""

    q = np.asarray(result["posterior"])
    m = np.asarray(result["charge_mean_adu"])
    v = np.asarray(result["charge_variance_adu2"])
    e = np.asarray(result["event_model_adu"])
    leftover = values - np.asarray(result["continuum_adu"]) - m
    return (variance + q * np.maximum(v, leftover**2)
            + q * (1.0 - q) * m**2 + (q * m - e) ** 2)


class _Spy:
    """Record every call of one function of the spectrum module."""

    def __init__(self, name: str) -> None:
        self.name, self.calls = name, []

    def __enter__(self):
        self.original = getattr(sp, self.name)

        def wrapped(*args, **kwargs):
            out = self.original(*args, **kwargs)
            self.calls.append((args, out))
            return out

        setattr(sp, self.name, wrapped)
        return self

    def __exit__(self, *exc) -> None:
        setattr(sp, self.name, self.original)


def test_variance_has_one_value_per_column_and_is_finite_off_bands() -> None:
    values, variance = _flat_spectrum()
    _, details = clean_spectrum(values, variance, _prior(), return_details=True)
    reported = np.asarray(details["variance_adu2"])
    assert reported.shape == values.shape and reported.dtype == np.float64
    assert not np.any(details["band_mask"])
    assert np.all(np.isfinite(reported)) and np.all(reported >= variance)


def test_columns_without_an_event_keep_their_measurement_variance() -> None:
    values, variance = _flat_spectrum()
    cleaned, details = clean_spectrum(values, variance, _prior(),
                                      return_details=True)
    assert cleaned[SPIKE_COLUMN] < values[SPIKE_COLUMN] - 500.0
    untouched = np.asarray(details["bayes_result"]["posterior"]) == 0.0
    assert np.count_nonzero(untouched) > COLUMNS // 2
    reported = np.asarray(details["variance_adu2"])
    assert np.array_equal(reported[untouched], variance[untouched])
    assert reported[SPIKE_COLUMN] > variance[SPIKE_COLUMN]


def _hard_spectrum() -> tuple[np.ndarray, np.ndarray]:
    """A spike, a comb too wide to be a particle, two touching events that
    together form an overlong accepted run, and a weak excursion the model
    weighs but does not subtract."""

    values, variance = _flat_spectrum()
    # 16 columns of excess measured as one feature 15.6 columns wide: vetoed
    values[100:116] += np.where(np.arange(16) % 2 == 0, 900.0, 500.0)
    values[300:307] += 900.0 * np.array([0.3, 0.6, 1.0, 0.9, 0.7, 0.4, 0.2])
    values[307:314] += 700.0 * np.array([0.2, 0.5, 1.0, 0.8, 0.6, 0.3, 0.15])
    values[350] += 62.0                         # weak
    return values, variance


def test_variance_follows_the_returned_posterior_through_every_exit() -> None:
    """The variance is built from the q, m, v and e that are returned: after
    the width veto, after an overlong run is trimmed, and when the loop stops
    at its iteration cap with the last two iterations still different."""

    values, variance = _hard_spectrum()
    config = dataclasses.replace(sp.BayesianSpectrumConfig(), local_blend=False,
                                 maximum_iterations=2)
    with _Spy("_posterior_and_charge") as posterior, \
            _Spy("_trim_long_runs") as trim:
        result = sp._bayesian_despike(values, variance, _prior(), config)

    q = np.asarray(result["posterior"])
    e = np.asarray(result["event_model_adu"])
    # the fixture reaches each case
    assert not result["converged"] and len(posterior.calls) == 2
    before_veto = np.asarray(posterior.calls[-1][1][0])
    vetoed = (before_veto > 0.0) & (q == 0.0)
    assert np.count_nonzero(vetoed) >= 5, "no probability was vetoed"
    trim_in, trim_out = np.asarray(trim.calls[-1][0][0]), np.asarray(trim.calls[-1][1])
    trimmed = (trim_in > 0.0) & (trim_out == 0.0)
    assert np.any(trimmed), "no accepted run was trimmed"
    first_m, last_m = (np.asarray(call[1][1]) for call in posterior.calls)
    assert not np.array_equal(first_m, last_m), "the two iterations agree"
    weighed = (q > 0.0) & (q < 0.5) & (e == 0.0)
    assert np.any(weighed), "no column was weighed without being subtracted"

    # what is returned is the last iteration's
    assert np.array_equal(result["charge_mean_adu"], posterior.calls[-1][1][1])
    assert np.array_equal(result["charge_variance_adu2"], posterior.calls[-1][1][2])
    assert np.array_equal(e, trim_out)

    reported = np.asarray(result["variance_adu2"])
    assert np.allclose(reported, _expected_variance(result, values, variance),
                       rtol=1e-12, atol=0.0)
    assert np.array_equal(reported[vetoed], variance[vetoed])
    assert np.all(reported[trimmed] > variance[trimmed])
    m = np.asarray(result["charge_mean_adu"])
    v = np.asarray(result["charge_variance_adu2"])
    assert np.all(reported[weighed] >= (variance + q * (v + m**2))[weighed] * (1 - 1e-12))


def test_variance_formula_holds_at_the_released_settings() -> None:
    values, variance = _hard_spectrum()
    result = sp._bayesian_despike(values, variance, _prior(),
                                  sp.BayesianSpectrumConfig())
    assert result["converged"]
    assert np.allclose(result["variance_adu2"],
                       _expected_variance(result, values, variance),
                       rtol=1e-12, atol=0.0)


def test_a_sparse_library_does_not_collapse_the_charge_uncertainty() -> None:
    """Six library charges, and an event that falls between two of them.  The
    posterior snaps to the nearest, so v is zero; the reported variance must
    still cover what the subtraction leaves in the column."""

    samples = np.array([120.0, 400.0, 1500.0, 6000.0, 15000.0, 28000.0])
    values, variance = _flat_spectrum(spike=3400.0)
    clean, _ = _flat_spectrum(spike=0.0)
    config = dataclasses.replace(sp.BayesianSpectrumConfig(), local_blend=False)
    result = sp._bayesian_despike(values, variance, _prior(samples), config)
    x = SPIKE_COLUMN
    q = float(result["posterior"][x])
    v = float(result["charge_variance_adu2"][x])
    m = float(result["charge_mean_adu"][x])
    assert q > 0.99 and v < 1.0e-6 * NOISE_VARIANCE, "the posterior did not collapse"
    assert m in samples
    error = float(result["spectrum"][x] - clean[x])
    assert abs(error) > 20.0 * np.sqrt(NOISE_VARIANCE)      # the miss is large
    reported = float(result["variance_adu2"][x])
    assert error**2 < 4.0 * reported                         # and is covered
    assert error**2 > 100.0 * (NOISE_VARIANCE + q * v)       # v alone would not

    # an event beyond the largest library charge is covered as well
    values, variance = _flat_spectrum(spike=45000.0)
    result = sp._bayesian_despike(values, variance, _prior(samples), config)
    error = float(result["spectrum"][x] - clean[x])
    assert abs(error) > 1000.0
    assert error**2 < 4.0 * float(result["variance_adu2"][x])


def test_blending_with_the_local_estimate_earns_no_smaller_variance() -> None:
    """A corrected column is averaged with its neighbours, but the reported
    variance stays that of the column's own measurement, never below it."""

    values, variance = _flat_spectrum()
    blended = sp._bayesian_despike(values, variance, _prior(),
                                   sp.BayesianSpectrumConfig())
    plain = sp._bayesian_despike(
        values, variance, _prior(),
        dataclasses.replace(sp.BayesianSpectrumConfig(), local_blend=False))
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
    assert np.array_equal(
        reported[~band],
        np.asarray(details["bayes_result"]["variance_adu2"])[~band])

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


# --- the calibrator a user calls -------------------------------------------
SPECTRUM_COLUMNS = 240
PEDESTAL_1D = 500.0


def _spectrum_stacks() -> tuple[np.ndarray, np.ndarray]:
    """A dark stack with particle events and a reference stack with one
    bright band on a flat level."""

    rng = np.random.default_rng(404)
    dark = PEDESTAL_1D + rng.normal(0.0, 5.0, (80, SPECTRUM_COLUMNS))
    for index in range(30):
        frame = 1 + 2 * index
        column = 10 + (7 * index) % (SPECTRUM_COLUMNS - 20)
        width = 1 + index % 3
        dark[frame, column:column + width] += 150.0 + 90.0 * index
    columns = np.arange(SPECTRUM_COLUMNS, dtype=float)
    signal = 400.0 + 9000.0 * np.exp(-0.5 * ((columns - 60.0) / 12.0) ** 2)
    reference = (PEDESTAL_1D + signal[None, :]
                 + rng.normal(0.0, 1.0, (60, SPECTRUM_COLUMNS))
                 * np.sqrt(25.0 + signal[None, :] / 4.0))
    return dark, reference


def test_spectrum_calibrator_reports_the_variance_of_its_correction() -> None:
    dark, reference = _spectrum_stacks()
    calibrator = SpectrumCalibrator.fit(dark, reference[1:], exposure_ms=1000.0)
    raw = reference[0].copy()
    hit = 150
    raw[hit:hit + 2] += 1200.0
    corrected, info = calibrator.correct(raw, return_info=True)
    assert info.corrected_mask[hit] and corrected[hit] < raw[hit] - 800.0

    # the same call through the documented lower-level function
    work = (raw - calibrator._dark.master_adu
            - float(np.median(raw - calibrator._reference.master_adu)))
    _, details = clean_spectrum(
        work, calibrator._reference.variance_adu2,
        calibrator._dark.particle_calibration, config=calibrator._config,
        return_details=True)
    band = np.asarray(details["band_mask"], dtype=bool)
    assert np.count_nonzero(band) >= 10 and not band[hit]
    assert info.variance_adu2.shape == (SPECTRUM_COLUMNS,)
    assert np.array_equal(info.variance_adu2, details["variance_adu2"],
                          equal_nan=True)
    assert np.array_equal(np.isnan(info.variance_adu2), band)
    assert info.extracted_spectrum_adu is None
    measured = np.asarray(calibrator._reference.variance_adu2)
    assert info.variance_adu2[hit] > measured[hit]
    quiet = ~band & ~info.corrected_mask
    assert np.count_nonzero(info.variance_adu2[quiet] == measured[quiet]) \
        > np.count_nonzero(quiet) // 2

    # and through the batch call
    _, infos = calibrator.correct_many(np.stack([reference[0], raw]),
                                       return_info=True)
    assert np.array_equal(infos[1].variance_adu2, info.variance_adu2,
                          equal_nan=True)
    assert not infos[0].event_found
    assert np.array_equal(np.isnan(infos[0].variance_adu2), band)


def test_correction_info_is_compatible_frozen_and_validated() -> None:
    mask = np.zeros(8, dtype=bool)
    info = CorrectionInfo(mask, 0.0)
    assert info.variance_adu2 is None and info.extracted_spectrum_adu is None
    assert not info.event_found
    assert not hasattr(info, "__dict__")
    try:
        info.removed_charge_adu = 1.0
    except dataclasses.FrozenInstanceError:
        pass
    else:
        raise AssertionError("CorrectionInfo is not frozen")

    source = np.ones(8)
    full = CorrectionInfo(mask, 0.0, variance_adu2=source,
                          extracted_spectrum_adu=np.arange(8.0))
    source[:] = 5.0                     # the caller's array is not aliased
    assert np.array_equal(full.variance_adu2, np.ones(8))
    assert not full.variance_adu2.flags.writeable
    assert not full.extracted_spectrum_adu.flags.writeable
    # an image mask has one row per detector row; the arrays follow columns
    CorrectionInfo(np.zeros((4, 8), dtype=bool), 0.0, variance_adu2=np.ones(8))
    for bad in (np.ones((2, 4)), np.ones(5), np.float64(1.0)):
        try:
            CorrectionInfo(mask, 0.0, variance_adu2=bad)
        except ValueError:
            continue
        raise AssertionError("a variance of the wrong shape was accepted")


# --- image mode -----------------------------------------------------------
PEDESTAL, READ_SIGMA, DIFFUSE, GAIN = 4000.0, 4.0, 4.0, 0.7
ROWS, IMAGE_COLUMNS, FRAMES = 64, 48, 40
TRACE_ROW, TRACE_SIGMA = 20.0, 3.0
EVENT_COLUMN = 24


def _image_stacks() -> tuple[np.ndarray, np.ndarray]:
    """A dark stack with particle events, and a sample stack whose noise is
    read noise plus the shot noise of its own light, as the model assumes."""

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
    optical = DIFFUSE + trace * amplitude[None, :]
    sample = (PEDESTAL + optical[None]
              + rng.normal(0.0, 1.0, (FRAMES, ROWS, IMAGE_COLUMNS))
              * np.sqrt(READ_SIGMA**2 + optical[None] / GAIN))
    return dark, sample


def _image_calibrator() -> tuple[ImageCalibrator, np.ndarray]:
    dark, sample = _image_stacks()
    calibrator = ImageCalibrator.fit(
        dark, sample[1:], np.zeros((ROWS, IMAGE_COLUMNS)))
    return calibrator, sample


def _details(calibrator: ImageCalibrator, frame: np.ndarray):
    return clean_image(
        np.asarray(frame, dtype=np.float64),
        calibrator._calibration.background_adu, calibrator._calibration.model,
        config=calibrator._config, return_details=True)[1]


def test_image_info_is_the_extracted_spectrum_and_its_own_variance() -> None:
    calibrator, sample = _image_calibrator()
    clean_frame = sample[0]
    untouched, clean_info = calibrator.correct(clean_frame, return_info=True)
    assert np.array_equal(untouched, clean_frame)
    assert clean_info.variance_adu2.shape == (IMAGE_COLUMNS,)
    assert clean_info.extracted_spectrum_adu.shape == (IMAGE_COLUMNS,)

    # a compact event on the trace
    hit = clean_frame.copy()
    hit[int(TRACE_ROW) - 1:int(TRACE_ROW) + 1, EVENT_COLUMN] += 1500.0
    corrected, info = calibrator.correct(hit, return_info=True)
    assert info.corrected_mask[:, EVENT_COLUMN].any()
    details = _details(calibrator, hit)
    assert bool(np.asarray(details["corrected"])[EVENT_COLUMN])
    assert np.array_equal(info.extracted_spectrum_adu, details["spectrum"])
    assert np.array_equal(info.variance_adu2, details["spectrum_variance"])
    # the pair is not swapped, and the corrected column is not the baseline
    assert not np.array_equal(info.variance_adu2, info.extracted_spectrum_adu)
    baseline = np.asarray(details["baseline_solve"]["variance"], dtype=float)
    assert info.variance_adu2[EVENT_COLUMN] != baseline[EVENT_COLUMN]
    assert info.variance_adu2[EVENT_COLUMN] > clean_info.variance_adu2[EVENT_COLUMN]
    elsewhere = np.ones(IMAGE_COLUMNS, dtype=bool)
    elsewhere[EVENT_COLUMN - 2:EVENT_COLUMN + 3] = False
    assert np.array_equal(info.variance_adu2[elsewhere],
                          clean_info.variance_adu2[elsewhere])


def test_image_variance_matches_the_scatter_of_the_extracted_spectrum() -> None:
    """A variance, not a standard deviation, and of this spectrum: across
    clean frames the extracted spectrum scatters by about what is reported."""

    calibrator, sample = _image_calibrator()
    spectra, variances = [], []
    for frame in sample:
        _, info = calibrator.correct(frame, return_info=True)
        spectra.append(info.extracted_spectrum_adu)
        variances.append(info.variance_adu2)
    spectra, variances = np.array(spectra), np.array(variances)
    finite = np.all(np.isfinite(variances), axis=0)
    assert np.count_nonzero(finite) > IMAGE_COLUMNS // 2
    ratio = np.var(spectra[:, finite], axis=0, ddof=1) \
        / np.median(variances[:, finite], axis=0)
    assert 0.7 < float(np.median(ratio)) < 1.4, float(np.median(ratio))


def test_image_variance_is_infinite_where_the_correction_abstains() -> None:
    calibrator, sample = _image_calibrator()
    hit = sample[0].copy()
    # charge over most of the trace in one column: nothing left to refit from
    hit[int(TRACE_ROW) - 7:int(TRACE_ROW) + 8, EVENT_COLUMN] += 3000.0
    _, info = calibrator.correct(hit, return_info=True)
    details = _details(calibrator, hit)
    abstained = np.asarray(details["abstain"], dtype=bool)
    assert abstained[EVENT_COLUMN], "the correction did not abstain"
    assert np.isinf(info.variance_adu2[EVENT_COLUMN])
    # the spectrum beside an infinite variance is not corrected
    _, clean_info = calibrator.correct(sample[0], return_info=True)
    assert info.extracted_spectrum_adu[EVENT_COLUMN] \
        > 5.0 * clean_info.extracted_spectrum_adu[EVENT_COLUMN]
    assert np.array_equal(np.isinf(info.variance_adu2),
                          np.isinf(np.asarray(details["spectrum_variance"])))
    assert np.all(np.isinf(info.variance_adu2[abstained]))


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
