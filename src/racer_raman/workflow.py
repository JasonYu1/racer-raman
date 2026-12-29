"""Simple calibration-to-correction workflows for detector measurements."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .calibration import (
    _ARTICLE_GAIN_E_PER_ADU,
    EventRate,
    ImageCalibration,
    ProjectedEvents,
    SpectrumDarkCalibration,
    TemporalStatistics,
    _fit_exposure_series,
    _nearly_saturated_adu,
    _warn_caller,
    calibrate_image,
    calibrate_spectrum_dark,
)
from .image import ImageConfig, clean_image
from .optical_profile import usual_half_width
from .spectrum import HybridSpectrumConfig, clean_spectrum

__all__ = ["CorrectionInfo", "ImageCalibrator", "SpectrumCalibrator"]

_REFERENCE_NOT_USED = (
    "open-shutter reference spectra are not used any more: the noise of a "
    "spectrum is calculated from the closed-shutter spectra, the detector "
    "gain and the spectrum itself"
)


def _is_dataframe(value: object) -> bool:
    return all(
        hasattr(value, attribute)
        for attribute in ("attrs", "columns", "index", "to_numpy")
    )


def _native_array(value: Any) -> np.ndarray:
    converter = getattr(value, "to_numpy", None)
    if callable(converter):
        return np.asarray(converter())
    return np.asarray(value)


def _numeric_array(name: str, value: Any) -> np.ndarray:
    array = _native_array(value)
    if array.dtype.kind not in "uif":
        raise ValueError(f"{name} must contain numeric detector values")
    return array


def _table_columns(value: Any) -> tuple[Any, ...] | None:
    if not _is_dataframe(value):
        return None
    if bool(getattr(value.columns, "has_duplicates", False)):
        raise ValueError("DataFrame detector columns must not contain duplicates")
    return tuple(value.columns.tolist())


def _matching_detector_columns(*values: Any) -> tuple[Any, ...] | None:
    columns = [result for value in values if (result := _table_columns(value))]
    if not columns:
        return None
    expected = columns[0]
    if any(candidate != expected for candidate in columns[1:]):
        raise ValueError("calibration DataFrame detector columns must match")
    return expected


def _validate_matching_image_rows(*values: Any) -> None:
    row_labels = []
    for value in values:
        if not _is_dataframe(value):
            continue
        rows = value.index.get_level_values("row").unique()
        row_labels.append(tuple(rows.tolist()))
    if row_labels and any(candidate != row_labels[0] for candidate in row_labels[1:]):
        raise ValueError("calibration image DataFrame detector rows must match")


def _validate_measurement_columns(
    name: str,
    value: Any,
    expected: tuple[Any, ...] | None,
) -> None:
    columns = _table_columns(value)
    if expected is not None and columns is not None and columns != expected:
        raise ValueError(f"{name} DataFrame detector columns do not match calibration")


def _metadata(value: Any) -> Mapping[str, Any]:
    attributes = getattr(value, "attrs", None)
    return attributes if isinstance(attributes, Mapping) else {}


def _resolved_positive_float(
    name: str,
    explicit: float | None,
    values: tuple[Any, ...],
    *,
    default: float | None,
) -> float:
    candidate: Any = explicit
    if candidate is None:
        # An attribute that is None says that the value is not known.
        inferred = [
            attrs[name]
            for value in values
            if (attrs := _metadata(value)).get(name) is not None
        ]
        if inferred:
            converted = [float(value) for value in inferred]
            if any(value != converted[0] for value in converted[1:]):
                raise ValueError(f"calibration DataFrame {name} attributes must match")
            candidate = converted[0]
        else:
            candidate = default
    if candidate is None:
        raise ValueError(
            f"{name} is required when calibration data have no {name} attribute"
        )
    result = float(candidate)
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _same_stack(one: Any, other: Any) -> bool:
    """Whether two image stacks are the same one, judged by the first frame.

    One of them may end earlier than the other.
    """

    return one is other or (
        tuple(one.shape[1:]) == tuple(other.shape[1:])
        and np.array_equal(np.asarray(one[0]), np.asarray(other[0]))
    )


def _image_stack(name: str, value: Any) -> Any:
    """An image stack as an array, or unread where it is an array-like store."""

    if (
        not _is_dataframe(value)
        and len(getattr(value, "shape", ())) == 3
        and hasattr(value, "dtype")
    ):
        return value
    array = _numeric_array(name, value)
    if not _is_dataframe(value):
        return array

    index = value.index
    if getattr(index, "nlevels", None) != 2 or tuple(index.names) != (
        "frame",
        "row",
    ):
        raise ValueError(f"{name} DataFrame index must be a (frame, row) MultiIndex")
    if bool(getattr(index, "has_duplicates", False)):
        raise ValueError(f"{name} DataFrame index must not contain duplicates")

    frame_level = index.get_level_values("frame")
    row_level = index.get_level_values("row")
    frame_ids = np.asarray(frame_level.unique())
    row_ids = np.asarray(row_level.unique())
    expected_size = frame_ids.size * row_ids.size
    if frame_ids.size == 0 or row_ids.size == 0 or expected_size != len(index):
        raise ValueError(f"{name} DataFrame must contain a complete frame-row grid")
    expected_frames = np.repeat(frame_ids, row_ids.size)
    expected_rows = np.tile(row_ids, frame_ids.size)
    frames_are_ordered = np.array_equal(np.asarray(frame_level), expected_frames)
    rows_are_ordered = np.array_equal(np.asarray(row_level), expected_rows)
    if not frames_are_ordered or not rows_are_ordered:
        raise ValueError(
            f"{name} DataFrame rows must be ordered as a complete (frame, row) grid"
        )
    return array.reshape(frame_ids.size, row_ids.size, array.shape[1])


def _spectrum_stack(name: str, value: Any) -> np.ndarray:
    array = _numeric_array(name, value)
    if array.ndim != 2:
        raise ValueError(f"{name} must have shape (frames, detector columns)")
    return array


def _spectrum_measurement(
    name: str,
    value: Any,
    expected_columns: tuple[Any, ...] | None,
) -> np.ndarray:
    array = _numeric_array(name, value)
    if _is_dataframe(value):
        if array.ndim != 2 or 1 not in array.shape:
            raise ValueError(f"{name} DataFrame must contain exactly one spectrum")
        if array.shape[0] == 1:
            labels = _table_columns(value)
            result = array[0]
        else:
            if bool(getattr(value.index, "has_duplicates", False)):
                raise ValueError(f"{name} DataFrame detector index must be unique")
            labels = tuple(value.index.tolist())
            result = array[:, 0]
        if expected_columns is not None and labels != expected_columns:
            raise ValueError(f"{name} detector columns do not match calibration")
        return result

    if array.ndim == 1 and expected_columns is not None and hasattr(value, "index"):
        labels = tuple(value.index.tolist())
        if labels != expected_columns:
            raise ValueError(f"{name} detector columns do not match calibration")
    return array


@dataclass(frozen=True, slots=True)
class CorrectionInfo:
    """Small summary of one correction: what changed, and how certain it is.

    ``corrected_mask`` marks the pixels or columns whose value changed.  In an
    image almost every lit pixel of a corrected column changes, most of them
    by very little; ``details["detected_support"]`` of ``clean_image`` marks
    the detected pixels alone, with one value for each lit pixel, in the order
    of ``model.support_y`` and ``model.support_x``.  In a row-summed spectrum
    the article also counts columns as detected that are likely part of an
    event but are left as measured; these are in ``details["mask"]`` of
    ``clean_spectrum``, and the bright bands in ``details["band_mask"]``.

    ``variance_adu2`` has one value per detector column, in ADU squared.

    From ``SpectrumCalibrator`` it is a variance for each value of the
    corrected spectrum: the noise variance of the measurement plus the
    uncertainty of the particle charge in that column, never taken smaller
    than what remains of the excess once the estimated charge is removed.
    It takes no credit for any averaging with neighboring columns, and it is
    not raised where the correction saw no event.  It is ``nan`` on bright
    bands, where the correction decides by a threshold and has no probability
    to build a variance from.

    From ``ImageCalibrator`` it is the variance of ``extracted_spectrum_adu``,
    the profile-weighted estimate of the optical signal summed over the rows
    of each column, without the first and the last detector row: where the
    lit rows reach the edge of the image, the light of that row is missing.
    The estimate is not cut at zero, so noise makes some values negative
    where there is little light.
    The variance takes the weight of each pixel in the final fit as known: it
    grows where pixels are left out or count less, but it carries no term for
    a wrong decision.  It is infinite where the correction abstained or
    the column lies outside the calibrated profile, and the extracted spectrum
    beside an infinite variance is not corrected.
    """

    corrected_mask: np.ndarray
    removed_charge_adu: float
    variance_adu2: np.ndarray | None = None
    extracted_spectrum_adu: np.ndarray | None = None

    def __post_init__(self) -> None:
        mask = np.array(self.corrected_mask, dtype=bool, copy=True)
        removed = float(self.removed_charge_adu)
        if not np.isfinite(removed):
            raise ValueError("removed_charge_adu must be finite")
        mask.setflags(write=False)
        object.__setattr__(self, "corrected_mask", mask)
        object.__setattr__(self, "removed_charge_adu", removed)
        for name in ("variance_adu2", "extracted_spectrum_adu"):
            value = getattr(self, name)
            if value is None:
                continue
            array = np.array(value, dtype=np.float64, copy=True)
            if array.ndim != 1 or mask.ndim == 0 or array.size != mask.shape[-1]:
                raise ValueError(f"{name} must have one value per detector column")
            array.setflags(write=False)
            object.__setattr__(self, name, array)

    @property
    def event_found(self) -> bool:
        """Whether the correction changed at least one detector value."""

        return bool(np.any(self.corrected_mask))

    @property
    def n_corrected(self) -> int:
        """Number of detector values changed by the correction."""

        return int(np.count_nonzero(self.corrected_mask))


@dataclass(frozen=True, slots=True)
class ImageCalibrator:
    """Fit once from image stacks and correct raw detector images."""

    _calibration: ImageCalibration = field(repr=False)
    _config: ImageConfig = field(repr=False)
    _detector_columns: tuple[Any, ...] | None = field(repr=False, default=None)

    def __post_init__(self) -> None:
        if not isinstance(self._calibration, ImageCalibration):
            raise TypeError("_calibration must be ImageCalibration")
        if not isinstance(self._config, ImageConfig):
            raise TypeError("_config must be ImageConfig")

    @classmethod
    def fit(
        cls,
        dark_frames_adu: Any,
        sample_frames_adu: Any,
        instrument_background_adu: Any = None,
        *,
        exposure_series: Mapping[float, tuple[Any, Any]] | None = None,
        trace_center_rows: np.ndarray | None = None,
        gain_e_per_adu: float | None = None,
        saturation_adu: float | None = None,
    ) -> ImageCalibrator:
        """Fit an image corrector from dark and open-shutter sample frames.

        Closed- and open-shutter frames at the exposure in use are enough.
        ``exposure_series`` adds both kinds of frames at two or more
        exposures of the same sample, ``{exposure_ms: (closed_shutter,
        open_shutter)}``.  It gives

        * the instrumental background, the light of each pixel that does not
          grow with the exposure time;
        * the rows that hold the light, and the row profile of columns with
          little light, both from the longest exposure;
        * more particle events, because those of all closed-shutter frames
          are pooled.  Where the series holds the exposure in use, give the
          same closed-shutter stack in both places, so that no event counts
          twice.  If one of the two ends earlier, the longer one is used.

        Without it, the light that falls on the detector during the readout
        is estimated from ``sample_frames_adu``, and the rows and the profile
        come from those frames alone.  The estimate is rougher the shorter the
        exposure, and it needs about 50 rows, after any binning, from the
        first lit row to the end of the image that is read last.  A smaller
        detector region needs ``exposure_series``.

        ``trace_center_rows`` gives the center of the lit rows in each
        column, counted from the first row of the images, for a caller who
        has located it otherwise, such as with a white-light source and
        ``locate_trace``.

        ``instrument_background_adu`` gives the background directly, for a
        caller who already has it.  A map of zeros counts as not measured.

        A stack may be a NumPy array, a DataFrame from ``read_image_zarr``, or
        an array-like store such as a Zarr or HDF5 dataset.
        """

        given = [dark_frames_adu, sample_frames_adu]
        if exposure_series is not None:
            if not isinstance(exposure_series, Mapping):
                raise TypeError(
                    "exposure_series must map an exposure in milliseconds to "
                    "a (closed_shutter, open_shutter) pair of image stacks"
                )
            given += [stack for pair in exposure_series.values() for stack in pair]
        detector_columns = _matching_detector_columns(*given)
        gain = _resolved_positive_float(
            "gain_e_per_adu",
            gain_e_per_adu,
            tuple(given),
            default=_ARTICLE_GAIN_E_PER_ADU,
        )
        saturation = _resolved_positive_float(
            "saturation_adu",
            saturation_adu,
            tuple(given),
            default=65535.0,
        )
        dark = _image_stack("dark_frames_adu", dark_frames_adu)
        sample = _image_stack("sample_frames_adu", sample_frames_adu)
        series = {
            exposure: tuple(_image_stack("exposure_series", stack) for stack in pair)
            for exposure, pair in (exposure_series or {}).items()
        }
        _validate_matching_image_rows(*given)
        if instrument_background_adu is not None and exposure_series is not None:
            raise ValueError(
                "give exposure_series or instrument_background_adu, not both"
            )
        longest_light = None
        other_dark: list[Any] = []
        if exposure_series is not None:
            background, longest_light = _fit_exposure_series(
                series, saturation_adu=saturation
            )
            # The stack at the exposure in use may be part of the series.
            for closed_shutter, _ in series.values():
                if not _same_stack(closed_shutter, dark):
                    other_dark.append(closed_shutter)
                elif closed_shutter.shape[0] > dark.shape[0]:
                    dark = closed_shutter
        elif instrument_background_adu is not None:
            background = _numeric_array(
                "instrument_background_adu", instrument_background_adu
            )
        else:
            background = np.zeros(tuple(dark.shape[1:]), dtype=np.float64)
        calibration = calibrate_image(
            dark,
            sample,
            background,
            longest_exposure_light_adu=longest_light,
            other_dark_frames_adu=other_dark,
            trace_center_rows=trace_center_rows,
            trace_half_width_rows=usual_half_width(int(dark.shape[1])),
            gain_e_per_adu=gain,
            saturation_adu=saturation,
            # 65,000 ADU for the 16-bit camera of the article
            charge_ceiling_adu=saturation * 65000.0 / 65535.0,
        )
        config = ImageConfig(
            gain_e_per_adu=gain,
            saturation_adu=saturation,
            maximum_peak_raw_adu=_nearly_saturated_adu(saturation),
        )
        config.validate()
        return cls(calibration, config, detector_columns)

    def correct(
        self,
        raw_image_adu: Any,
        *,
        return_info: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, CorrectionInfo]:
        """Return one corrected image in the same raw ADU scale as the input."""

        _validate_measurement_columns(
            "raw_image_adu",
            raw_image_adu,
            self._detector_columns,
        )
        raw = _numeric_array("raw_image_adu", raw_image_adu)
        if raw.ndim != 2:
            raise ValueError("raw_image_adu must be a 2-D detector image")
        if np.any(~np.isfinite(raw)):
            raise ValueError("raw_image_adu must be finite")
        raw64 = np.asarray(raw, dtype=np.float64)
        cleaned64, details = clean_image(
            raw64,
            self._calibration.background_adu,
            self._calibration.model,
            config=self._config,
            return_details=True,
        )
        changed = np.asarray(cleaned64 != raw64, dtype=bool)
        if np.any(changed):
            corrected = raw64.copy()
            corrected[changed] = cleaned64[changed]
            removed = float(np.sum(raw64[changed] - corrected[changed]))
        else:
            corrected = np.array(raw, copy=True)
            removed = 0.0
        if not return_info:
            return corrected
        return corrected, CorrectionInfo(
            changed,
            removed,
            variance_adu2=details["spectrum_variance"],
            extracted_spectrum_adu=details["spectrum"],
        )


@dataclass(frozen=True, slots=True)
class SpectrumCalibrator:
    """Fit once from closed-shutter spectra and correct raw row-summed spectra."""

    _dark: SpectrumDarkCalibration = field(repr=False)
    # Not used: the noise is calculated, no longer measured in open-shutter
    # spectra.  The place is kept for callers that build this object directly.
    _reference: TemporalStatistics | None = field(repr=False)
    _saturation_adu: float = field(repr=False)
    _config: HybridSpectrumConfig = field(repr=False)
    _detector_columns: tuple[Any, ...] | None = field(repr=False, default=None)
    _gain_e_per_adu: float | None = field(repr=False, default=None)

    def __post_init__(self) -> None:
        if not isinstance(self._dark, SpectrumDarkCalibration):
            raise TypeError("_dark must be SpectrumDarkCalibration")
        if not isinstance(self._config, HybridSpectrumConfig):
            raise TypeError("_config must be HybridSpectrumConfig")
        if self._reference is not None:
            _warn_caller(_REFERENCE_NOT_USED, DeprecationWarning)
        if self._gain_e_per_adu is None:
            _warn_caller(
                "gain_e_per_adu is not given, so the shot noise is calculated "
                f"with {_ARTICLE_GAIN_E_PER_ADU:g} electrons per ADU, the gain "
                "of the camera of the article; give the gain of your camera"
            )
            object.__setattr__(self, "_gain_e_per_adu", _ARTICLE_GAIN_E_PER_ADU)
        for name in ("_saturation_adu", "_gain_e_per_adu"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)

    @classmethod
    def fit(
        cls,
        dark_frames_adu: Any,
        reference_frames_adu: Any = None,
        *,
        exposure_ms: float | None = None,
        gain_e_per_adu: float | None = None,
        saturation_adu: float | None = None,
        particle_events: ProjectedEvents | None = None,
        event_rate: EventRate | None = None,
    ) -> SpectrumCalibrator:
        """Fit a spectrum corrector from closed-shutter spectra.

        ``dark_frames_adu`` gives the level and the noise of each column with
        the shutter closed.  ``gain_e_per_adu`` is the detector gain in
        electrons per ADU.  From these two and the brightness of a spectrum
        its noise is calculated, so no open-shutter spectra are needed.
        ``reference_frames_adu``, the open-shutter spectra in which earlier
        versions measured the noise, is still accepted, but nothing except its
        attributes is read.

        ``particle_events`` are the particle charges and widths measured in
        image-mode dark frames by ``project_image_events``, and ``event_rate``
        is the event rate fitted across exposures by ``fit_event_rate``.
        Together they give the calibration of the published method.  Without
        ``event_rate`` the rate is measured in ``dark_frames_adu``.  Without
        ``particle_events`` the charges are those of the few events found in
        ``dark_frames_adu``, which leaves a large event poorly matched.
        """

        if reference_frames_adu is not None:
            _warn_caller(_REFERENCE_NOT_USED, DeprecationWarning)
        given = (dark_frames_adu, reference_frames_adu)
        detector_columns = _matching_detector_columns(dark_frames_adu)
        exposure = _resolved_positive_float(
            "exposure_ms",
            exposure_ms,
            given,
            default=None,
        )
        saturation = _resolved_positive_float(
            "saturation_adu",
            saturation_adu,
            given,
            default=65535.0,
        )
        gain = gain_e_per_adu
        if any(_metadata(value).get("gain_e_per_adu") is not None for value in given):
            gain = _resolved_positive_float(
                "gain_e_per_adu",
                gain_e_per_adu,
                given,
                default=None,
            )
        dark = calibrate_spectrum_dark(
            _spectrum_stack("dark_frames_adu", dark_frames_adu),
            exposure_ms=exposure,
            saturation_adu=saturation,
            particle_events=particle_events,
            event_rate=event_rate,
        )
        return cls(
            dark,
            None,
            saturation,
            HybridSpectrumConfig(),
            detector_columns,
            gain,
        )

    def correct(
        self,
        raw_spectrum_adu: Any,
        *,
        return_info: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, CorrectionInfo]:
        """Return one corrected spectrum in the raw input ADU scale."""

        raw = _spectrum_measurement(
            "raw_spectrum_adu",
            raw_spectrum_adu,
            self._detector_columns,
        )
        if raw.ndim != 1:
            raise ValueError("raw_spectrum_adu must be a 1-D spectrum")
        if raw.size != self._dark.master_adu.size:
            raise ValueError("raw_spectrum_adu size does not match calibration")
        if np.any(~np.isfinite(raw)):
            raise ValueError("raw_spectrum_adu must be finite")
        if np.any(raw >= self._saturation_adu):
            raise ValueError("raw_spectrum_adu must be below saturation_adu")

        raw64 = np.asarray(raw, dtype=np.float64)
        work = raw64 - self._dark.master_adu
        cleaned_work, details = clean_spectrum(
            work,
            self._dark.variance_adu2,
            self._dark.particle_calibration,
            gain_e_per_adu=self._gain_e_per_adu,
            config=self._config,
            return_details=True,
        )
        changed = np.asarray(cleaned_work != work, dtype=bool)
        if np.any(changed):
            corrected = raw64.copy()
            corrected[changed] += cleaned_work[changed] - work[changed]
            removed = float(np.sum(raw64[changed] - corrected[changed]))
        else:
            corrected = np.array(raw, copy=True)
            removed = 0.0
        if not return_info:
            return corrected
        return corrected, CorrectionInfo(
            changed,
            removed,
            variance_adu2=details["variance_adu2"],
        )

    def correct_many(
        self,
        raw_spectra_adu: Any,
        *,
        return_info: bool = False,
    ) -> Any:
        """Correct a stack of spectra while preserving a DataFrame layout."""

        _validate_measurement_columns(
            "raw_spectra_adu",
            raw_spectra_adu,
            self._detector_columns,
        )
        raw = _numeric_array("raw_spectra_adu", raw_spectra_adu)
        if raw.ndim != 2:
            raise ValueError(
                "raw_spectra_adu must have shape (spectra, detector columns)"
            )
        if raw.shape[0] == 0:
            raise ValueError("raw_spectra_adu must contain at least one spectrum")
        if raw.shape[1] != self._dark.master_adu.size:
            raise ValueError(
                "raw_spectra_adu detector columns do not match calibration"
            )
        if np.any(~np.isfinite(raw)):
            raise ValueError("raw_spectra_adu must be finite")
        if np.any(raw >= self._saturation_adu):
            raise ValueError("raw_spectra_adu must be below saturation_adu")

        corrected_rows = []
        information = []
        for spectrum in raw:
            corrected, info = self.correct(spectrum, return_info=True)
            corrected_rows.append(corrected)
            information.append(info)

        summaries = tuple(information)
        if any(info.event_found for info in summaries):
            corrected_values = np.stack(corrected_rows)
            if _is_dataframe(raw_spectra_adu):
                corrected_batch = type(raw_spectra_adu)(
                    corrected_values,
                    index=raw_spectra_adu.index.copy(),
                    columns=raw_spectra_adu.columns.copy(),
                )
            else:
                corrected_batch = corrected_values
        elif _is_dataframe(raw_spectra_adu):
            corrected_batch = raw_spectra_adu.copy(deep=True)
        else:
            corrected_batch = np.array(raw, copy=True)

        if _is_dataframe(raw_spectra_adu):
            corrected_batch.attrs.clear()
            corrected_batch.attrs.update(deepcopy(dict(_metadata(raw_spectra_adu))))

        if not return_info:
            return corrected_batch
        return corrected_batch, summaries
