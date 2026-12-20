# RACER

[![CI](https://github.com/JasonYu1/racer-raman/actions/workflows/ci.yml/badge.svg)](https://github.com/JasonYu1/racer-raman/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24124902.svg)](https://doi.org/10.5281/zenodo.24124902)

Readout-aware cosmic-ray event removal for Raman spectroscopy.

Two methods, one per detector readout mode:

- **RACER-2D** corrects two-dimensional detector frames. It tests each pixel
  against the calibrated optical row profile, so a particle is separated from
  Raman signal by where its charge sits across the detector rows.
- **RACER-1D** corrects row-summed (full vertical binning) spectra, where the
  row coordinate has been summed away. It relies instead on measured charge
  distributions and local spectral structure, switching between an
  empirical-Bayes branch and a masked-baseline branch on bright bands.

```bash
pip install racer-raman
```

Or `pip install -e .` from a clone of the repository, to work on the code.

```python
from racer_raman import ImageCalibrator, SpectrumCalibrator
```

## Workflow

1. Supply matching closed-shutter and open-shutter calibration acquisitions.
   The image path also requires a per-pixel instrumental background map
   (`instrument_background_adu`), fitted separately over an open-shutter
   exposure series; the calibration performs no exposure-series fit of its
   own and will not run without it.
2. Fit an image or spectrum calibrator.
3. Pass it one or more raw measurements.
4. Receive corrected output when an event is detected, or an unchanged copy when no correction is needed.

Calibration and measurement data must use the same exposure, detector readout, binning, gain, and region of interest.

## Uncertainty

`correct(..., return_info=True)` also returns `info.variance_adu2`, one value per detector column in ADU squared.

- **RACER-1D**: the measurement variance plus the uncertainty of the particle charge in that column. That uncertainty is never taken smaller than what remains of the excess once the estimated charge is removed. The variance takes no credit for the averaging with neighbouring columns that a corrected value receives. It is not raised where the correction saw no event, and it is `nan` on bright bands, where the correction decides by a threshold and has no probability to build a variance from.
- **RACER-2D**: the variance of `info.extracted_spectrum_adu`, the profile-weighted estimate of the optical signal in each column. It grows as pixels are excluded as particle charge. It is conditional on those decisions and carries no term for a wrong one. It is infinite where the correction abstained, and there the extracted spectrum is not corrected.

## Examples

- [RACER-2D, image readout](https://github.com/JasonYu1/racer-raman/blob/main/notebooks/racer-2d.ipynb)
- [RACER-1D, batch row-summed spectra](https://github.com/JasonYu1/racer-raman/blob/main/notebooks/racer-1d.ipynb)

Measured closed-shutter and polystyrene Zarr data are included under [data](https://github.com/JasonYu1/racer-raman/tree/main/data).

## License

MIT. See [LICENSE](https://github.com/JasonYu1/racer-raman/blob/main/LICENSE).
