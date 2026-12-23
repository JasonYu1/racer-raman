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
   For images, frames at two or more exposures are optional: pass them as
   `exposure_series={exposure_ms: (closed_shutter, open_shutter)}`. RACER-2D
   then also measures the light level that does not grow with exposure time.
   With one exposure, that level is taken as zero.
2. Fit an image or spectrum calibrator.
3. Pass it one or more raw measurements.
4. Receive corrected output when an event is detected, or an unchanged copy when no correction is needed.

Calibration and measurement data must use the same exposure, detector readout, binning, gain, and region of interest.

## Particle events for RACER-1D

A row-summed dark stack holds few particle events, too few to show how much charge an event can leave in a column. RACER-1D therefore takes its particle charges from image-mode dark frames, and its event rate from a line fitted across exposures:

```python
from racer_raman import SpectrumCalibrator, fit_event_rate, project_image_events

# closed shutter, image readout: (frames, rows, columns) each, any exposure
events = project_image_events(image_dark_frames_a, image_dark_frames_b)
# closed shutter, row-summed readout, keyed by exposure in milliseconds
rate = fit_event_rate({200: dark_200ms, 1000: dark_1s, 5000: dark_5s})

calibrator = SpectrumCalibrator.fit(
    dark_1s, reference_1s, exposure_ms=1000,
    particle_events=events, event_rate=rate,
)
```

- `project_image_events` finds each event in the image frames and sums its charge down the detector rows, as full vertical binning does. The frames must cover the rows and columns that the row-summed readout reads, at the same gain; their exposure does not matter. A stack may be a NumPy array, or a Zarr or HDF5 dataset, which is read a few frames at a time.
- Give each image stack at least 300 frames. Each pixel's noise is measured from its own frames, and with fewer of them read noise can be reported as small particle events; the function warns when that can happen. Values that are not finite, as in frames that were never written, count as missing frames.
- `fit_event_rate` needs dark stacks at two or more exposures, all of the same detector columns. It is optional: without it, the rate is the one measured in the dark stack given to `fit`. That rate is uneven from one exposure to the next, and a short exposure may hold no event at all.
- Events are pooled in the order the stacks are given. The calibration keeps at most 4,000 of the charges, drawn at random from that list, so the same stacks in another order give a different draw from the same distribution.
- `events` holds two arrays, `column_charges_adu` and `event_widths`. Save them to reuse the measurement, and rebuild it with `ProjectedEvents(column_charges_adu, event_widths)`.

Without `particle_events`, `fit` builds the charge list from the events in the row-summed dark stack alone, and warns. That list is short, so a large event is only partly removed.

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
