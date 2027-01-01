"""Checks that the package does what the article describes.

Runnable directly (``python tests/test_settings.py``) so it needs nothing
beyond the package's own dependencies; the ``test_`` names also let pytest
collect it if that is ever added.

The first tests compare the default settings with Table S1 of the article.
The others check rules that a setting alone does not show: which pixels and
columns are detected beside an event, how RACER-2D fits a column that holds
one, and how RACER-1D calculates its noise.
"""
from __future__ import annotations

import dataclasses
import inspect
import sys
import traceback
import warnings
from pathlib import Path

import numpy as np
from scipy.integrate import simpson

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from racer_raman import (  # noqa: E402
    BayesianSpectrumConfig,
    HybridSpectrumConfig,
    ImageConfig,
    MaskedBaselineConfig,
    SpectrumCalibrator,
    clean_spectrum,
)
from racer_raman import calibration as cal  # noqa: E402
from racer_raman import image as image_module  # noqa: E402
from racer_raman import spectrum as spectrum_module  # noqa: E402

SATURATION = 65535.0
GAIN = 0.7
COLUMNS = 240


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
            growth_residual_z=5.0,
            use_diagonal_connectivity=True,
            maximum_component_width_columns=40,
            maximum_peak_raw_adu=60000.0,
            neighbor_rounds=3,
            neighbor_detection_probability=0.5,
            minimum_data_fraction=0.02,
            minimum_information_fraction=0.02,
            minimum_finite_center_fraction=0.5,
        ),
    )
    # measured by the calibration, and used as they are only without one
    _check(
        image_module.ParticlePrior,
        dict(
            neighbor_probability=(0.12, 0.72),
            neighbor_mean_charge_adu=(964.0, 1799.0),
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


LIT_ROWS = slice(6, 18)
# The pixels of an event that hold 2,500 ADU each, and its faint last pixel.
EVENTS = {
    # directly beside one of them
    "row": (((11, 20), (11, 21)), (11, 22)),
    # beside two
    "corner": (((11, 20), (11, 21), (12, 20)), (12, 21)),
    # beside all four, none of which lies directly beside another
    "ring": (((10, 21), (11, 20), (11, 22), (12, 21)), (11, 21)),
}


def _frame_with_an_event(
    edge_adu: float,
    light_adu: float = 40.0,
    width_rows: float = np.inf,
    event: str = "row",
) -> tuple:
    """A frame with light and one event whose last pixel holds ``edge_adu``.

    The row profile is flat unless ``width_rows`` is given.  With a flat one,
    every lit row of a column has the same share of the light and the same
    noise, and the fit of a column without an event is the sum of these rows.
    The columns of the event and those beside it have no noise.
    """

    rows, columns = 24, 40
    distance = np.arange(rows)[LIT_ROWS, None] - 11.5
    shape = np.zeros((rows, columns))
    shape[LIT_ROWS] = np.exp(-0.5 * (distance / width_rows) ** 2)
    template = 40.0 * shape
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
    noise[:, 19:24] = 0.0
    light = light_adu * shape
    frame = light + noise * np.sqrt(16.0 + np.maximum(light, 0.0) / GAIN)
    bright, faint = EVENTS[event]
    for pixel in bright:
        frame[pixel] += 2500.0
    frame[faint] += edge_adu
    return frame, model


def _cleaned(frame: np.ndarray, model, config: ImageConfig | None = None) -> tuple:
    """The details of a correction, with its sets of pixels as images."""

    _, details = image_module.clean_image(
        frame, np.zeros_like(frame), model, config=config, return_details=True
    )
    images = []
    for name in ("accepted_support", "neighbor_support", "detected_support"):
        image = np.zeros(frame.shape, dtype=bool)
        image[model.support_y, model.support_x] = details[name]
        images.append(image)
    return details, *images


def test_a_likely_event_pixel_beside_an_event_is_detected() -> None:
    """35 ADU above the signal: too little to belong to the event itself."""

    frame, model = _frame_with_an_event(35.0)
    for limit, found in ((0.5, True), (1.0, False)):
        _, accepted, _, detected = _cleaned(
            frame, model, ImageConfig(neighbor_detection_probability=limit)
        )
        assert accepted[11, 20:22].all() and not accepted[11, 22]
        assert detected[11, 20:22].all() and detected[11, 22] == found, limit
        # nothing is detected away from the event
        assert not detected[:, :19].any() and not detected[:, 24:].any()


def test_an_event_grows_through_pixels_five_noise_units_bright() -> None:
    """The last pixel stands 4.9 of them above the spectrum, or 5.1."""

    for edge_adu, joins in ((44.0, False), (46.0, True)):
        _, accepted, _, _ = _cleaned(*_frame_with_an_event(edge_adu))
        assert accepted[11, 20] and accepted[11, 21], edge_adu
        assert accepted[11, 22] == joins, edge_adu


def _number_beside(pixels: np.ndarray) -> np.ndarray:
    """How many of the marked pixels lie directly beside each pixel."""

    number = np.zeros(pixels.shape, dtype=int)
    for row, column in np.argwhere(pixels):
        for down, right in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            number[row + down, column + right] += 1
    return number


def _directly_beside(pixels: np.ndarray) -> np.ndarray:
    return (_number_beside(pixels) > 0) & ~pixels


def test_a_pixel_beside_two_event_pixels_needs_less_charge() -> None:
    """28 ADU count beside two or four event pixels, but not beside one."""

    for event, found in (("row", False), ("corner", True), ("ring", True)):
        frame, model = _frame_with_an_event(28.0, event=event)
        _, accepted, judged, detected = _cleaned(frame, model)
        bright, faint = EVENTS[event]
        assert sorted(map(tuple, np.argwhere(accepted))) == sorted(bright), event
        assert judged[faint] and detected[faint] == found, event


def test_a_pixel_at_the_corner_of_an_event_is_not_judged_again() -> None:
    """The same 35 ADU count only directly beside the event."""

    frame, model = _frame_with_an_event(0.0)
    frame[12, 22] = 40.0 + 35.0
    _, accepted, judged, detected = _cleaned(frame, model)
    assert np.argwhere(accepted).tolist() == [[11, 20], [11, 21]]
    assert np.array_equal(judged, _directly_beside(accepted))
    assert not detected[12, 22]


def _judged(
    excess: float, variance: float, share: float, mean: float
) -> tuple[float, float]:
    """Whether a pixel holds charge, and how much of it to remove.

    By numerical integration over the charge.  A ``share`` of such pixels hold
    charge, with the given ``mean``.
    """

    sigma = variance**0.5
    charge = np.linspace(
        max(0.0, excess - 12.0 * sigma), max(0.0, excess) + 12.0 * sigma, 20001
    )
    density = np.exp(-charge / mean - 0.5 * ((excess - charge) / sigma) ** 2) / mean
    present = share * simpson(density, x=charge)
    absent = (1.0 - share) * np.exp(-0.5 * (excess / sigma) ** 2)
    removed = share * simpson(density * charge, x=charge)
    return present / (present + absent), removed / (present + absent)


def _last_step(
    frame: np.ndarray, model, accepted: np.ndarray, config: ImageConfig
) -> tuple:
    """Step 10 of Algorithm S1, written out pixel by pixel."""

    base = image_module._base_inference(frame, np.zeros_like(frame), model, config)
    pixel = model.support_y, model.support_x
    profile, probability, charge, dark = (np.zeros(frame.shape) for _ in range(4))
    profile[pixel] = model.support_profile
    probability[pixel] = base["event_probability"]
    charge[pixel] = base["expected_charge"]
    dark[pixel] = model.support_detector_variance_adu2
    spectrum = np.array(base["solve"]["spectrum"])
    beside = _directly_beside(accepted) & (profile > 0.0)
    number = _number_beside(accepted)
    prior = model.particle_prior
    probability[accepted], charge[accepted] = 1.0, 0.0

    def noise(row: int, column: int) -> float:
        light = profile[row, column] * spectrum[column]
        return dark[row, column] + max(light, 0.0) / config.gain_e_per_adu

    def judge(pixels: np.ndarray) -> None:
        for row, column in np.argwhere(pixels):
            light = profile[row, column] * spectrum[column]
            case = 1 if number[row, column] >= 2 else 0
            probability[row, column], charge[row, column] = _judged(
                frame[row, column] - light,
                noise(row, column),
                prior.neighbor_probability[case],
                prior.neighbor_mean_charge_adu[case],
            )

    def fit() -> tuple[np.ndarray, np.ndarray]:
        values, precision = np.zeros(spectrum.size), np.zeros(spectrum.size)
        for row, column in np.argwhere(profile > 0.0):
            share = profile[row, column]
            weight = (1.0 - probability[row, column]) * share / noise(row, column)
            values[column] += weight * (frame[row, column] - charge[row, column])
            precision[column] += weight * share
        return values / precision, 1.0 / precision

    for _ in range(config.neighbor_rounds):
        judge(beside)
        spectrum = fit()[0]
    variance = fit()[1]
    judge(accepted)
    detected = accepted | (beside & (probability >= 0.5))
    return spectrum, variance, probability, charge, detected


def test_a_column_with_an_event_is_fitted_as_in_algorithm_s1() -> None:
    """With light and without, where the fitted value is negative.

    The last pixel of the event is just bright enough to be judged part of
    it, or bright enough to belong to it by itself.  It lies beside one, two
    or four other pixels of the event.  In the last five cases the camera and
    the particles are others.
    """

    article = (ImageConfig(), {})
    other = (
        ImageConfig(gain_e_per_adu=1.3, neighbor_rounds=2),
        dict(
            neighbor_probability=(0.25, 0.6),
            neighbor_mean_charge_adu=(900.0, 1400.0),
        ),
    )
    for (config, particles), event, light_adu, edge_adu, by_itself in (
        (article, "row", 40.0, 36.0, False),
        (article, "row", -3.0, 18.0, False),
        (article, "row", 40.0, 70.0, True),
        (article, "corner", 40.0, 30.0, False),
        (article, "corner", -3.0, 16.0, False),
        (article, "corner", 40.0, 70.0, True),
        (article, "ring", 40.0, 30.0, False),
        (other, "row", 40.0, 28.0, False),
        (other, "row", -3.0, 18.0, False),
        (other, "row", 40.0, 60.0, True),
        (other, "corner", 40.0, 26.0, False),
        (other, "ring", -3.0, 16.0, False),
    ):
        frame, model = _frame_with_an_event(
            edge_adu, light_adu, width_rows=3.0, event=event
        )
        model = dataclasses.replace(
            model,
            particle_prior=dataclasses.replace(model.particle_prior, **particles),
        )
        details, accepted, _, detected = _cleaned(frame, model, config)
        spectrum, variance, probability, charge, expected = _last_step(
            frame, model, accepted, config
        )
        assert np.array_equal(detected, expected)
        last = EVENTS[event][1]
        assert expected[last] and accepted[last] == by_itself, (event, edge_adu)
        fitted = expected.any(axis=0)
        assert np.array_equal(details["corrected"], fitted)
        assert (spectrum[fitted] < 0.0).any() == (light_adu < 0.0)
        pixel = model.support_y, model.support_x
        for found, wanted in (
            (details["spectrum"][fitted], spectrum[fitted]),
            (details["spectrum_variance"][fitted], variance[fitted]),
            (details["event_probability"], probability[pixel]),
            (details["expected_charge"], charge[pixel]),
        ):
            assert np.allclose(found, wanted, rtol=1.0e-9, atol=1.0e-9), (
                event, light_adu)
        # detected pixels take the fitted light, others lose their charge
        cleaned = frame - np.where(fitted, charge, 0.0)
        cleaned[expected] = (model.profile * spectrum)[expected]
        assert np.allclose(details["cleaned_image"], cleaned), light_adu
        subtracted = image_module.clean_image(
            frame, np.zeros_like(frame), model, config=config, repair="subtract"
        )
        assert np.allclose(subtracted, frame - np.where(fitted, charge, 0.0))


def test_a_column_without_a_correction_keeps_its_plain_fit() -> None:
    """Negative values too, and in a column whose event is left uncorrected."""

    frame, model = _frame_with_an_event(0.0, light_adu=-1.0)
    plain = frame[LIT_ROWS].sum(axis=0)
    details, *_ = _cleaned(frame, model)
    kept = ~np.asarray(details["corrected"])
    assert (plain[kept] < 0.0).any() and (plain[kept] > 0.0).any()
    assert np.allclose(details["spectrum"][kept], plain[kept])
    assert np.allclose(
        details["spectrum_variance"][kept],
        12.0 * 16.0 + np.maximum(plain[kept], 0.0) / GAIN,
    )
    # only the inference works with values cut at zero
    assert np.min(details["solve"]["spectrum"]) == 0.0

    # nearly saturated: the event is found, but not corrected, and in its
    # column the pixel beside another event is not judged either
    frame[11, 20] = 62000.0
    frame[8, 18:20] = 2500.0
    details, _, judged, detected = _cleaned(frame, model)
    assert details["abstain"][20] and not detected[:, 20].any()
    assert detected[8, 18:20].all() and judged[8, 17] and not judged[8, 20]
    assert np.array_equal(details["cleaned_image"][:, 20], frame[:, 20])
    assert np.isclose(details["spectrum"][20], frame[LIT_ROWS, 20].sum())
    assert np.isinf(details["spectrum_variance"][20])


def test_a_column_with_too_little_left_is_given_up_after_the_fit() -> None:
    """The event covers the rows that hold nearly all the light of column 21."""

    frame, model = _frame_with_an_event(50.0, width_rows=1.0)
    frame[10:14, 21] += 2500.0
    details, _, judged, detected = _cleaned(frame, model)
    assert not details["abstain_columns"].any()
    assert np.flatnonzero(details["abstain"]).tolist() == [21]
    assert np.isinf(details["spectrum_variance"][21])
    assert not detected[:, 21].any()
    assert np.array_equal(details["cleaned_image"][:, 21], frame[:, 21])
    # the pixel beside the event, in the next column, is judged all the same
    assert judged[11, 22] and detected[11, 22]
    assert np.flatnonzero(details["corrected"]).tolist() == [20, 22]


def test_an_event_that_reaches_into_a_given_up_column_keeps_its_neighbors() -> None:
    """Column 20 is given up for the first event, not for the second."""

    frame, model = _frame_with_an_event(0.0)
    frame[11, 20:22] = 62000.0, 40.0 + 38.0
    frame[8, 20:22] = 2500.0
    frame[8, 19] = 40.0 + 38.0
    details, accepted, judged, detected = _cleaned(frame, model)
    assert np.flatnonzero(details["abstain"]).tolist() == [20]
    assert not accepted[8, 19] and judged[8, 19] and detected[8, 19]
    assert np.flatnonzero(details["corrected"]).tolist() == [19, 21]
    # the first event is not accepted, so nothing is judged beside it
    assert not judged[11].any() and not detected[11].any()
    # and no pixel of the given-up column counts as part of an event
    assert np.argwhere(accepted).tolist() == [[8, 21]]


def test_a_saturated_pixel_does_not_count_in_the_fit() -> None:
    """The brightest rows are clipped, and the event lies on a dim one."""

    frame, model = _frame_with_an_event(0.0, 90000.0, width_rows=3.0)
    frame[6, 30:32] += 5000.0
    frame = np.minimum(frame, SATURATION)
    details, *_ = _cleaned(frame, model)
    assert np.count_nonzero(frame[:, 30] == SATURATION) == 4
    light = 90000.0 * np.exp(-0.5 * (np.arange(-5.5, 6.0) / 3.0) ** 2).sum()
    assert details["corrected"][30]
    assert abs(details["spectrum"][30] / light - 1.0) < 0.01


def test_impossible_settings_for_the_neighbors_are_refused() -> None:
    prior = _frame_with_an_event(0.0)[1].particle_prior
    # one number stands for both cases
    both = dataclasses.replace(
        prior, neighbor_probability=0.4, neighbor_mean_charge_adu=1700
    )
    assert both.neighbor_probability == (0.4, 0.4)
    assert both.neighbor_mean_charge_adu == (1700.0, 1700.0)
    for change in (
        lambda: dataclasses.replace(prior, neighbor_probability=0.0),
        lambda: dataclasses.replace(prior, neighbor_probability=(0.0, 0.7)),
        lambda: dataclasses.replace(prior, neighbor_probability=(0.1, 1.0)),
        lambda: dataclasses.replace(prior, neighbor_probability=(0.1, 0.5, 0.7)),
        lambda: dataclasses.replace(prior, neighbor_mean_charge_adu=(900.0, 0.0)),
        lambda: dataclasses.replace(prior, neighbor_mean_charge_adu=(np.nan, 900.0)),
        lambda: dataclasses.replace(prior, neighbor_mean_charge_adu=[900.0]),
        ImageConfig(neighbor_rounds=0).validate,
        ImageConfig(neighbor_detection_probability=0.0).validate,
        ImageConfig(neighbor_detection_probability=1.5).validate,
    ):
        try:
            change()
        except ValueError as error:
            assert "neighbor" in str(error), error
        else:
            raise AssertionError("an impossible setting was accepted")


def _dark_spectra(rng: np.random.Generator, columns: int) -> np.ndarray:
    """Row-summed closed-shutter spectra with some events in them."""

    dark = 500.0 + rng.normal(0.0, 5.0, (60, columns))
    for index in range(30):
        column = (7 * index) % (columns - 3)
        dark[2 * index, column : column + 2] += 400.0 + 60.0 * index
    return dark


def _dark(rng: np.random.Generator, columns: int):
    """The calibration from such spectra."""

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cal.calibrate_spectrum_dark(
            _dark_spectra(rng, columns), exposure_ms=1000.0
        )


def _light() -> np.ndarray:
    """The light of each column in ADU: a weak level and one bright band."""

    columns = np.arange(COLUMNS, dtype=float)
    return 300.0 + 20000.0 * np.exp(-0.5 * ((columns - 70.0) / 12.0) ** 2)


def _recorded(
    rng: np.random.Generator, light: np.ndarray, frames: int
) -> np.ndarray:
    """Raw spectra: light counted in electrons on top of the closed shutter."""

    electrons = rng.poisson(light * GAIN, (frames, light.size))
    return 500.0 + rng.normal(0.0, 5.0, electrons.shape) + electrons / GAIN


def _with_an_event(spectrum: np.ndarray) -> np.ndarray:
    hit = np.array(spectrum, dtype=float)
    hit[150:153] += (2500.0, 900.0, 120.0)
    return hit


class _Columns(list):
    """What the package asks of the column labels of a pandas table."""

    has_duplicates = False

    def tolist(self) -> list:
        return list(self)


class _Table:
    """Spectra as ``read_spectrum_zarr`` returns them, without pandas."""

    def __init__(self, spectra: np.ndarray, **attributes: float | None) -> None:
        self.attrs = attributes
        self.columns = _Columns(range(spectra.shape[1]))
        self.index = range(spectra.shape[0])
        self._values = spectra

    def to_numpy(self) -> np.ndarray:
        return self._values


def _fit(frames: object, *reference: object, **keywords: float):
    """A calibrator, and the warnings of ``fit`` but that on few events."""

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        calibrator = SpectrumCalibrator.fit(
            frames, *reference, exposure_ms=1000.0, **keywords
        )
    said = [item for item in caught if "charge list" not in str(item.message)]
    assert len(caught) == len(said) + 1
    return calibrator, said


def _same_correction(one: object, other: object, raw: np.ndarray) -> bool:
    """Same corrected spectrum and same variance, bit for bit."""

    (first, first_info), (second, second_info) = (
        calibrator.correct(raw, return_info=True) for calibrator in (one, other)
    )
    assert first_info.event_found and second_info.event_found
    return np.array_equal(first, second) and np.array_equal(
        first_info.variance_adu2, second_info.variance_adu2, equal_nan=True
    )


def test_the_noise_is_calculated_from_the_light_in_two_runs() -> None:
    rng = np.random.default_rng(21)
    dark = _dark(rng, COLUMNS)
    light = _light()
    light[200:220] = 0.0
    values = _with_an_event(_recorded(rng, light, 1)[0]) - dark.master_adu
    # An event on the band as well, too large for this charge list: only the
    # branch for bright bands removes it.
    values[80:82] += (6000.0, 2000.0)
    results = []
    for on_bands in (True, False):
        config = HybridSpectrumConfig(use_masked_baseline_on_bands=on_bands)

        def once(variance: np.ndarray) -> tuple[np.ndarray, dict]:
            return clean_spectrum(
                values, variance, dark.particle_calibration,
                config=config, return_details=True,
            )

        first, _ = once(dark.variance_adu2 + np.maximum(values, 0.0) / GAIN)
        noise = dark.variance_adu2 + np.maximum(first, 0.0) / GAIN
        second, expected = once(noise)
        # the charge of the event counts as light in the first run only, and
        # some columns without light lie below the dark level
        assert first[150] < values[150]
        assert (first[80] < values[80]) == on_bands
        assert not np.array_equal(first, second)
        assert np.any(first < 0.0)

        cleaned, details = clean_spectrum(
            values, dark.variance_adu2, dark.particle_calibration,
            gain_e_per_adu=GAIN, config=config, return_details=True,
        )
        assert np.array_equal(cleaned, second)
        assert np.array_equal(details["noise_variance_adu2"], noise)
        for name in (
            "mask", "band_mask", "branch", "event_model_adu", "variance_adu2"
        ):
            assert np.array_equal(
                details[name], expected[name], equal_nan=True
            ), name
        assert np.array_equal(cleaned, clean_spectrum(
            values, dark.variance_adu2, dark.particle_calibration,
            gain_e_per_adu=GAIN, config=config,
        ))
        results.append(details["band_mask"])
    assert np.any(results[0]) and not np.any(results[1])


def test_a_spectrum_without_an_event_has_the_noise_of_its_light() -> None:
    rng = np.random.default_rng(22)
    dark = _dark(rng, COLUMNS)
    values = _recorded(rng, _light(), 1)[0] - dark.master_adu
    cleaned, details = clean_spectrum(
        values, dark.variance_adu2, dark.particle_calibration,
        gain_e_per_adu=GAIN, return_details=True,
    )
    assert np.array_equal(cleaned, values)
    assert np.array_equal(
        details["noise_variance_adu2"],
        dark.variance_adu2 + np.maximum(values, 0.0) / GAIN,
    )


def test_without_a_gain_the_variance_given_is_the_whole_noise() -> None:
    rng = np.random.default_rng(23)
    dark = _dark(rng, COLUMNS)
    values = _with_an_event(_recorded(rng, _light(), 1)[0]) - dark.master_adu
    variance = dark.variance_adu2 + _light() / GAIN
    config = HybridSpectrumConfig()
    cleaned, details = clean_spectrum(
        values, variance, dark.particle_calibration, return_details=True
    )
    assert np.array_equal(details["noise_variance_adu2"], variance)
    band = np.asarray(details["band_mask"], dtype=bool)
    assert np.any(band)
    for columns, result in (
        (band, spectrum_module._masked_baseline_despike(
            values, variance, config.masked)),
        (~band, spectrum_module._bayesian_despike(
            values, variance, dark.particle_calibration, config.bayes)),
    ):
        assert np.array_equal(cleaned[columns], result["spectrum"][columns])


def test_the_calculated_noise_is_the_one_light_has() -> None:
    """Against the spread of 400 simulated spectra, in both bright and weak."""

    rng = np.random.default_rng(24)
    dark, light = _dark(rng, COLUMNS), _light()
    spectra = _recorded(rng, light, 400)
    measured = np.var(spectra, axis=0, ddof=1)
    _, details = clean_spectrum(
        spectra[0] - dark.master_adu, dark.variance_adu2,
        dark.particle_calibration, gain_e_per_adu=GAIN, return_details=True,
    )
    ratio = details["noise_variance_adu2"] / measured
    for columns in (light > 5000.0, light < 400.0):
        assert np.count_nonzero(columns) > 20
        assert abs(np.median(ratio[columns]) - 1.0) < 0.1, np.median(ratio[columns])


def test_the_noise_of_a_bright_spectrum_is_not_taken_for_events() -> None:
    rng = np.random.default_rng(25)
    calibrator, _ = _fit(_dark_spectra(rng, COLUMNS), gain_e_per_adu=GAIN)
    spectra = _recorded(rng, _light(), 40)
    _, summaries = calibrator.correct_many(spectra, return_info=True)
    assert sum(info.event_found for info in summaries) == 0
    # with the noise of the closed shutter alone it would be
    dark = calibrator._dark
    changed = [
        np.any(clean_spectrum(
            values, dark.variance_adu2, dark.particle_calibration) != values)
        for values in spectra - dark.master_adu
    ]
    assert np.count_nonzero(changed) == len(changed)


def test_a_raw_spectrum_loses_the_dark_level_and_nothing_else() -> None:
    rng = np.random.default_rng(26)
    frames = _dark_spectra(rng, COLUMNS)
    raw = _with_an_event(_recorded(rng, _light(), 1)[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dark = cal.calibrate_spectrum_dark(frames, exposure_ms=1000.0)
    values = raw - dark.master_adu
    cleaned, details = clean_spectrum(
        values, dark.variance_adu2, dark.particle_calibration,
        gain_e_per_adu=GAIN, return_details=True,
    )
    changed = cleaned != values
    assert np.all(changed[150:152])

    calibrator, said = _fit(frames, gain_e_per_adu=GAIN)
    assert not said
    corrected, info = calibrator.correct(raw, return_info=True)
    assert np.array_equal(info.corrected_mask, changed)
    assert np.array_equal(corrected[~changed], raw[~changed])
    assert np.allclose(
        corrected[changed], (cleaned + dark.master_adu)[changed],
        rtol=0.0, atol=1.0e-6,
    )
    assert np.array_equal(
        info.variance_adu2, details["variance_adu2"], equal_nan=True
    )


def test_a_spectrum_of_another_size_is_refused() -> None:
    rng = np.random.default_rng(30)
    calibrator, _ = _fit(_dark_spectra(rng, COLUMNS), gain_e_per_adu=GAIN)
    spectra = _recorded(rng, _light(), 2)
    for call, given in (
        (calibrator.correct, spectra[0, :-1]),
        (calibrator.correct, spectra[0, :1]),
        (calibrator.correct_many, spectra[:, :-1]),
    ):
        try:
            call(given)
        except ValueError as error:
            assert "match calibration" in str(error), error
        else:
            raise AssertionError("a spectrum of another size was accepted")


def test_open_shutter_spectra_are_accepted_but_not_used() -> None:
    rng = np.random.default_rng(27)
    frames = _dark_spectra(rng, COLUMNS)
    raw = _with_an_event(_recorded(rng, _light(), 1)[0])
    alone, said = _fit(frames, gain_e_per_adu=GAIN)
    assert not said
    for reference in (_recorded(rng, 0.2 * _light(), 60), frames, np.ones((2, 7))):
        given, said = _fit(frames, reference, gain_e_per_adu=GAIN)
        assert [item.category for item in said] == [DeprecationWarning]
        assert "reference spectra are not used" in str(said[0].message)
        assert Path(said[0].filename).name == Path(__file__).name
        assert _same_correction(given, alone, raw)


def test_what_a_table_of_open_shutter_spectra_says_is_still_read() -> None:
    rng = np.random.default_rng(33)
    frames = _dark_spectra(rng, COLUMNS)
    spectra = _recorded(rng, _light(), 60)
    known = {"exposure_ms": 1000.0, "saturation_adu": 30000.0, "gain_e_per_adu": 1.4}
    for tables in (
        (frames, _Table(spectra, **known)),
        (_Table(frames), _Table(spectra, **known)),
        (_Table(frames, **known), _Table(spectra, **known)),
        (_Table(frames, **known), spectra),
        (_Table(frames, **dict.fromkeys(known)), _Table(spectra, **known)),
        (_Table(frames, **known), _Table(spectra, **dict.fromkeys(known))),
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            calibrator = SpectrumCalibrator.fit(*tables)
        said = {str(item.message)[:12] for item in caught}
        assert said == {"open-shutter", "the particle"}, said
        assert calibrator._saturation_adu == 30000.0
        assert calibrator._gain_e_per_adu == 1.4
    # a contradiction between the two is an error, not a choice
    for name in known:
        other = dict(known, **{name: 1.0 + known[name]})
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                SpectrumCalibrator.fit(
                    _Table(frames, **known), _Table(spectra, **other)
                )
        except ValueError as error:
            assert name in str(error), error
        else:
            raise AssertionError(f"two values of {name} were accepted")


def test_a_calibrator_put_together_by_hand_says_what_it_assumes() -> None:
    """It holds a place for the open-shutter spectra of earlier versions."""

    rng = np.random.default_rng(34)
    frames = _dark_spectra(rng, COLUMNS)
    raw = _with_an_event(_recorded(rng, _light(), 1)[0])
    fitted, _ = _fit(frames, gain_e_per_adu=0.7)
    dark, config = fitted._dark, HybridSpectrumConfig()
    measured = cal.calibrate_spectrum_reference(
        _recorded(rng, 0.2 * _light(), 60), dark
    )
    for reference, gain, expected in (
        (measured, (), [DeprecationWarning, UserWarning]),
        (None, (), [UserWarning]),
        (None, (0.7,), []),
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            line = inspect.currentframe().f_lineno + 1
            by_hand = SpectrumCalibrator(
                dark, reference, SATURATION, config, None, *gain
            )
        assert [item.category for item in caught] == expected
        for item in caught:
            assert Path(item.filename).name == Path(__file__).name
            assert line <= item.lineno <= line + 2, (line, item.lineno)
        assert _same_correction(by_hand, fitted, raw)


def test_the_gain_is_given_or_read_or_assumed_with_a_warning() -> None:
    rng = np.random.default_rng(28)
    frames = _dark_spectra(rng, COLUMNS)
    raw = _with_an_event(_recorded(rng, _light(), 1)[0])
    given, said = _fit(frames, gain_e_per_adu=1.4)
    assert not said
    # read from the stack, and what is given comes first
    for table, keywords in (
        (_Table(frames, gain_e_per_adu=1.4), {}),
        (_Table(frames, gain_e_per_adu=9.0), {"gain_e_per_adu": 1.4}),
    ):
        calibrator, said = _fit(table, **keywords)
        assert not said
        assert _same_correction(calibrator, given, raw)
    article, said = _fit(frames, gain_e_per_adu=0.7)
    assert not said and not _same_correction(article, given, raw)
    for unknown in (frames, _Table(frames), _Table(frames, gain_e_per_adu=None)):
        assumed, said = _fit(unknown)
        assert [item.category for item in said] == [UserWarning]
        message = str(said[0].message)
        assert "gain_e_per_adu is not given" in message and "0.7" in message
        assert Path(said[0].filename).name == Path(__file__).name
        assert _same_correction(assumed, article, raw)


def test_a_gain_that_cannot_be_is_refused() -> None:
    rng = np.random.default_rng(29)
    frames = _dark_spectra(rng, COLUMNS)
    dark = _dark(rng, COLUMNS)
    values = _recorded(rng, _light(), 1)[0] - dark.master_adu
    for wrong in (0.0, -0.7, np.nan, np.inf):
        for call in (
            lambda: clean_spectrum(
                values, dark.variance_adu2, dark.particle_calibration,
                gain_e_per_adu=wrong,
            ),
            lambda: SpectrumCalibrator.fit(
                frames, exposure_ms=1000.0, gain_e_per_adu=wrong
            ),
            lambda: SpectrumCalibrator(
                dark, None, SATURATION, HybridSpectrumConfig(), None, wrong
            ),
        ):
            try:
                call()
            except ValueError as error:
                assert "gain_e_per_adu" in str(error), error
            else:
                raise AssertionError(f"a gain of {wrong} was accepted")


def test_the_measured_noise_is_that_between_successive_spectra() -> None:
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
