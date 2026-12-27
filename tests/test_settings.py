"""Checks that the package does what the article describes.

Runnable directly (``python tests/test_settings.py``) so it needs nothing
beyond the package's own dependencies; the ``test_`` names also let pytest
collect it if that is ever added.

The first tests compare the default settings with Table S1 of the article.
The others check rules that a setting alone does not show: which pixels and
columns are reported beside an event, and where RACER-1D takes its noise from.
"""
from __future__ import annotations

import inspect
import sys
import traceback
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from racer_raman import (  # noqa: E402
    BayesianSpectrumConfig,
    HybridSpectrumConfig,
    ImageConfig,
    MaskedBaselineConfig,
)
from racer_raman import calibration as cal  # noqa: E402
from racer_raman import image as image_module  # noqa: E402
from racer_raman import spectrum as spectrum_module  # noqa: E402

SATURATION = 65535.0


def _check(where: object, expected: dict) -> None:
    for name, value in expected.items():
        found = getattr(where, name)
        assert found == value, (name, found, value)


def _defaults(function: object) -> dict:
    return {
        name: parameter.default
        for name, parameter in inspect.signature(function).parameters.items()
    }


def test_image_correction_settings_are_those_of_table_s1() -> None:
    _check(
        ImageConfig(),
        dict(
            baseline_iterations=6,
            maximum_iterations=100,
            convergence_fraction=1.0e-4,
            ring_radii=(1, 2),
            ring_minimum_counts=(3, 8),
            seed_residual_z=1.0,
            curvature_threshold=8.0,
            growth_residual_z=4.0,
            use_diagonal_connectivity=True,
            maximum_component_width_columns=40,
            maximum_peak_raw_adu=60000.0,
            halo_radius=1,
            halo_residual_z=0.0,
            halo_conditional_prior=0.0875,
            halo_report_probability=0.5,
            minimum_data_fraction=0.02,
            minimum_information_fraction=0.02,
            minimum_finite_center_fraction=0.5,
        ),
    )


def test_image_calibration_settings_are_those_of_table_s1() -> None:
    found = _defaults(cal.calibrate_image)
    expected = dict(
        pilot_frames=31,
        variance_clip_sigma=6.0,
        minimum_sigma_adu=0.5,
        event_seed_sigma=8.0,
        event_grow_sigma=3.0,
        row_smoothing_sigma_rows=6.0,
        minimum_row_probability=1.0e-10,
        maximum_row_probability=0.05,
        maximum_amplitude_components=5,
        trace_half_width_rows=20,
        profile_smoothing_width_columns=9,
        profile_training_frames=25,
        minimum_profile_snr=3.0,
        full_profile_snr=15.0,
    )
    assert {name: found[name] for name in expected} == expected
    assert _defaults(cal.fit_instrument_background)["open_frames"] == 51


def test_spectrum_settings_are_those_of_table_s1() -> None:
    config = HybridSpectrumConfig()
    _check(
        config,
        dict(
            band_median_window=21,
            band_minimum_sigma=20.0,
            band_minimum_width=13.0,
        ),
    )
    _check(
        config.bayes,
        dict(
            continuum_penalty=0.3,
            continuum_penalty_order=3,
            continuum_mask_guard=1,
            broad_smoothing_sigma=2.0,
            broad_robust_sigma=3.0,
            maximum_iterations=8,
            convergence_adu=1.0e-3,
            evaluation_residual_sigma=2.0,
            subtraction_threshold=0.5,
            confirmation_threshold=0.5,
            adjacency_incidence=0.5,
            report_threshold=0.3,
            maximum_particle_width=13.0,
            limit_accepted_run=True,
            local_blend=True,
            local_estimate_sigma=3.0,
            width_baseline_columns=101,
            width_assignment_rel_height=0.95,
        ),
    )
    _check(
        config.masked,
        dict(
            penalty=0.3,
            penalty_order=3,
            threshold_sigma=5.0,
            neighbor_sigma=3.0,
            mask_guard=0,
            maximum_iterations=8,
        ),
    )
    # so that a caller who changes one setting keeps the others
    assert config.bayes == BayesianSpectrumConfig()
    assert config.masked == MaskedBaselineConfig()
    dark = _defaults(cal.calibrate_spectrum_dark)
    assert (dark["seed_sigma"], dark["growth_sigma"]) == (8.0, 3.0)
    assert dark["maximum_samples"] == 4000
    assert dark["temporal_iterations"] == 2


def _masked(spectrum: np.ndarray, **options) -> np.ndarray:
    """Columns that the branch for bright bands takes for an event."""

    config = MaskedBaselineConfig(**options)
    result = spectrum_module._masked_baseline_despike(
        spectrum, np.full(spectrum.size, 100.0), config
    )
    return np.flatnonzero(result["mask"])


def test_a_column_beside_an_event_needs_less_to_count_as_event() -> None:
    column = np.arange(200, dtype=float)
    spectrum = 5000.0 * np.exp(-0.5 * ((column - 100.0) / 15.0) ** 2)
    spectrum[100] += 900.0
    spectrum[101] += 80.0
    # as strong, but beside nothing
    spectrum[60] += 80.0
    assert _masked(spectrum, neighbor_sigma=None).tolist() == [100]
    assert _masked(spectrum).tolist() == [100, 101]


def _frame_with_an_event(edge_adu: float) -> tuple:
    """A flat row profile and one event whose last pixel holds ``edge_adu``."""

    rows, columns = 24, 40
    template = np.zeros((rows, columns))
    template[6:18] = 40.0
    trace = template > 0.0
    prior = image_module.ParticlePrior(
        row_probability=np.full(rows, 1.0e-5),
        amplitude_scales_adu=np.array([60.0, 1500.0]),
        amplitude_weights=np.array([0.3, 0.7]),
        maximum_event_pixels=60,
    )
    model = image_module.build_image_model(
        template,
        trace,
        prior,
        detector_variance_adu2=np.full((rows, columns), 16.0),
    )
    rng = np.random.default_rng(2)
    noise = rng.normal(0.0, 1.0, template.shape)
    frame = template + noise * np.sqrt(16.0 + template / 0.7)
    frame[11, 20:22] = 40.0 + 2500.0
    frame[11, 22] = 40.0 + edge_adu
    return frame, model


def test_a_likely_event_pixel_beside_an_event_is_reported() -> None:
    """35 ADU above the signal: too little to belong to the event itself."""

    frame, model = _frame_with_an_event(35.0)
    background = np.zeros_like(frame)
    reported = {}
    for limit in (0.5, 1.0):
        _, details = image_module.clean_image(
            frame,
            background,
            model,
            config=ImageConfig(halo_report_probability=limit),
            return_details=True,
        )
        image = np.zeros(frame.shape, dtype=bool)
        image[model.support_y, model.support_x] = details["accepted_support"]
        reported[limit] = image
        detected = np.zeros(frame.shape, dtype=bool)
        detected[model.support_y, model.support_x] = details["detected_support"]
        assert detected[11, 20:22].all() and not detected[11, 22]
    assert reported[0.5][11, 20:23].all()
    assert not reported[1.0][11, 22]
    # nothing is reported away from the event
    assert not reported[0.5][:, :19].any() and not reported[0.5][:, 24:].any()


def _dark(rng: np.random.Generator, columns: int):
    """A row-summed dark calibration with some events in it."""

    dark = 500.0 + rng.normal(0.0, 5.0, (60, columns))
    for index in range(30):
        column = (7 * index) % (columns - 3)
        dark[2 * index, column : column + 2] += 400.0 + 60.0 * index
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cal.calibrate_spectrum_dark(dark, exposure_ms=1000.0)


def test_the_noise_is_that_between_successive_spectra() -> None:
    """A sample that slowly bleaches is not noisy, and an event is not noise."""

    rng = np.random.default_rng(11)
    frames, columns, noise = 120, 90, 20.0
    shape = 1000.0 + 800.0 * np.sin(np.arange(columns) / 9.0)
    fading = np.linspace(1.3, 0.7, frames)[:, None] * shape[None, :]
    spectra = 2000.0 + fading + rng.normal(0.0, noise, (frames, columns))
    spectra[40, 30:32] += 9000.0
    measured = cal.calibrate_spectrum_reference(spectra, _dark(rng, columns))
    sigma = np.sqrt(measured.variance_adu2)
    assert abs(np.median(sigma) / noise - 1.0) < 0.1, np.median(sigma)
    assert abs(np.median(sigma[29:33]) / noise - 1.0) < 0.25, sigma[29:33]
    # the spread about the median spectrum would have been much larger
    centered = spectra - np.median(spectra, axis=1, keepdims=True)
    assert np.median(np.std(centered, axis=0)) > 3.0 * noise


def test_few_reference_spectra_give_a_warning() -> None:
    rng = np.random.default_rng(12)
    dark = _dark(rng, 90)
    for frames, expected in ((49, 1), (50, 0)):
        spectra = 3000.0 + rng.normal(0.0, 20.0, (frames, 90))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cal.calibrate_spectrum_reference(spectra, dark)
        assert len(caught) == expected, [str(item.message) for item in caught]


def test_a_threshold_below_the_limit_for_neighbors_is_explained() -> None:
    try:
        MaskedBaselineConfig(threshold_sigma=2.5)
    except ValueError as error:
        assert "None for one threshold" in str(error), error
    else:
        raise AssertionError("the limit for neighbors was above the threshold")
    alone = MaskedBaselineConfig(threshold_sigma=2.5, neighbor_sigma=None)
    assert alone.neighbor_sigma is None


def test_a_spectrum_of_few_columns_gets_no_band_where_there_is_none() -> None:
    """The median under a band spans more columns than this spectrum has."""

    values = 1000.0 + np.random.default_rng(5).normal(0.0, 5.0, 40)
    widths = spectrum_module.spectral_peak_width(
        values, np.full(40, 25.0), 6.0, 101
    )
    assert not np.any(widths), widths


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
            print("      %s" % line[:300])
    print("\n%d/%d passed" % (len(tests) - failed, len(tests)))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
