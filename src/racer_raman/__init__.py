"""Readout-aware cosmic-ray correction for spectroscopic measurements."""

from .calibration import (
    EventRate,
    ImageCalibration,
    ProjectedEvents,
    SpectrumDarkCalibration,
    TemporalStatistics,
    calibrate_image,
    calibrate_spectrum_dark,
    calibrate_spectrum_reference,
    estimate_temporal_statistics,
    fit_event_rate,
    fit_instrument_background,
    project_image_events,
)
from .image import (
    ImageConfig,
    ImageModel,
    ParticlePrior,
    build_image_model,
    clean_image,
)
from .optical_profile import locate_trace
from .spectrum import (
    BayesianSpectrumConfig,
    HybridSpectrumConfig,
    MaskedBaselineConfig,
    SpectrumCalibration,
    build_spectrum_calibration,
    clean_spectrum,
)
from .workflow import CorrectionInfo, ImageCalibrator, SpectrumCalibrator
from .zarr_io import read_image_zarr, read_spectrum_zarr

__all__ = [
    "BayesianSpectrumConfig",
    "CorrectionInfo",
    "EventRate",
    "HybridSpectrumConfig",
    "ImageCalibration",
    "ImageCalibrator",
    "ImageConfig",
    "ImageModel",
    "MaskedBaselineConfig",
    "ParticlePrior",
    "ProjectedEvents",
    "SpectrumCalibration",
    "SpectrumCalibrator",
    "SpectrumDarkCalibration",
    "TemporalStatistics",
    "build_image_model",
    "build_spectrum_calibration",
    "calibrate_image",
    "calibrate_spectrum_dark",
    "calibrate_spectrum_reference",
    "clean_image",
    "clean_spectrum",
    "estimate_temporal_statistics",
    "fit_event_rate",
    "fit_instrument_background",
    "locate_trace",
    "project_image_events",
    "read_image_zarr",
    "read_spectrum_zarr",
]
