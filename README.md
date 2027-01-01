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

1. Record closed-shutter acquisitions and, for RACER-2D, open-shutter acquisitions of the sample.
2. Fit an image or spectrum calibrator, with the gain of your detector.
3. Pass it one or more raw measurements.
4. Receive corrected output when an event is detected, or an unchanged copy when no correction is needed.

Calibration and measurement data must use the same exposure, detector readout, binning, gain, and region of interest.

## Calibrating RACER-2D

Closed- and open-shutter images at the exposure in use are enough. Images of the same sample at two or more exposures, as in the paper, give a better calibration:

```python
from racer_raman import ImageCalibrator

# one exposure
calibrator = ImageCalibrator.fit(dark_1s, sample_1s)

# several, keyed by exposure in milliseconds: (closed shutter, open shutter)
calibrator = ImageCalibrator.fit(
    dark_1s, sample_1s,
    exposure_series={
        100: (dark_100ms, sample_100ms),
        1000: (dark_1s, sample_1s),
        5000: (dark_5s, sample_5s),
    },
)
```

- **Light collected during the readout.** If light reaches the detector while it is read out, each row that passes the lit rows collects some. This light does not grow with the exposure time, and at short exposures it can exceed the signal. A series measures it in every pixel. With one exposure it is estimated from the open-shutter images, which is rougher. This hardly matters for the corrected image, but it does for the extracted spectrum (`info.extracted_spectrum_adu`). For the samples of the paper, its sum over all columns lies within 15% of the sum from a series at 2 s and longer, within about a third at 0.2 to 1 s, and at up to about twice that sum at 0.1 s. Weakly lit columns can be off by more, by up to about half at 2 s, so use a series to compare the heights of bands. The estimate also needs about 50 rows, after any binning, from the first lit row to the end of the image that is read last; for a smaller detector region, give a series. `fit` warns when it sees such light but cannot tell it from the signal.
- **Saturated bands.** A pixel that is nearly saturated at one exposure of a series is fitted from the others. Give at least two exposures at which the strongest band is not saturated; `fit` warns otherwise.
- **Lit rows and row profile.** With a series, the lit rows come from the longest exposure, and so does the row profile of a column that holds little light at the exposure in use. `fit` warns when the images show no clearly lit rows. The first and last detector rows never count as lit, so `info.extracted_spectrum_adu` lacks their light where the lit rows reach the edge of the image.
- **Particle events.** RACER-2D leaves an event uncorrected if it covers more pixels than the largest event in the closed-shutter images. These should therefore hold at least a hundred events, which took about 400 images in the paper; `fit` warns when there are fewer. The events also show how often a pixel directly beside one hit pixel, or beside two or more, is hit as well, and with how much charge; RACER-2D uses this to find the faint edges of an event. A series pools the events of all its closed-shutter images. Where it includes the exposure in use, give the same closed-shutter stack in both places, as above, so that no event counts twice.
- **White light.** The paper located the lit rows with a white-light source. To do this, subtract its average image at a shorter exposure from the one at a longer exposure, pass the difference to `locate_trace`, and pass the result to `fit` as `trace_center_rows`. With the images of the paper, this gives the paper's rows to within two rows.
- **Noise.** The noise of each pixel is its noise without light, from the closed-shutter images, plus the shot noise of the light on it: the light collected during the readout and the pixel's share of the spectrum. The gain converts light to shot noise. With one exposure, other light that falls on all rows, such as room light, counts as well. With a series it does not, and `fit` warns when there is much of it in columns with little light from the sample: there it can be taken for particle charge.
- **Gain.** `fit` takes 0.7 electrons per ADU, the gain of the camera of the paper, unless you pass `gain_e_per_adu`.

A stack may be a NumPy array, a DataFrame from `read_image_zarr`, or a Zarr or HDF5 dataset. Closed-shutter datasets are read a few images at a time.

## Calibrating RACER-1D

RACER-1D needs closed-shutter data and the gain of the detector, but no open-shutter spectra:

```python
from racer_raman import SpectrumCalibrator

calibrator = SpectrumCalibrator.fit(dark_1s, exposure_ms=1000, gain_e_per_adu=0.7)
```

- **Closed-shutter spectra.** Recorded at the exposure in use, they give the dark level of each column and its noise without light. About ten are enough for that. They hold too few particle events, so give `particle_events` and `event_rate` as well, as in the next section.
- **Noise.** The shot noise of the light in each column follows from its brightness in the spectrum and the gain, and is added to the noise without light. The correction runs twice, the second time with the noise calculated from the corrected spectrum, so that the charge of an event does not count as light.
- **Gain.** Without `gain_e_per_adu`, `fit` takes 0.7 electrons per ADU, the gain of the camera of the paper, and warns.

## Particle events for RACER-1D

A row-summed dark stack holds few particle events, too few to show how much charge an event can leave in a column. RACER-1D therefore takes its particle charges from image-mode dark frames, and its event rate from a line fitted across exposures:

```python
from racer_raman import SpectrumCalibrator, fit_event_rate, project_image_events

# closed shutter, image readout: (frames, rows, columns) each, any exposure
events = project_image_events(image_dark_frames_a, image_dark_frames_b)
# closed shutter, row-summed readout, keyed by exposure in milliseconds
rate = fit_event_rate({200: dark_200ms, 1000: dark_1s, 5000: dark_5s})

calibrator = SpectrumCalibrator.fit(
    dark_1s, exposure_ms=1000, gain_e_per_adu=0.7,
    particle_events=events, event_rate=rate,
)
```

- `project_image_events` finds each event in the image frames and sums its charge down the detector rows, as full vertical binning does. The frames must cover the rows and columns that the row-summed readout reads, at the same gain; their exposure does not matter. A stack may be a NumPy array, or a Zarr or HDF5 dataset, which is read a few frames at a time.
- Give each image stack at least 300 frames. Each pixel's noise is measured from its own frames, and with fewer of them read noise can be taken for small particle events; the function warns when that can happen. Values that are not finite, as in frames that were never written, count as missing frames.
- `fit_event_rate` needs dark stacks at two or more exposures, all of the same detector columns. It is optional: without it, the rate is the one measured in the dark stack given to `fit`. That rate is uneven from one exposure to the next, and a short exposure may hold no event at all.
- Events are pooled in the order the stacks are given. The calibration keeps at most 4,000 of the charges, drawn at random from that list, so the same stacks in another order give a different draw from the same distribution.
- `events` holds two arrays, `column_charges_adu` and `event_widths`. Save them to reuse the measurement, and rebuild it with `ProjectedEvents(column_charges_adu, event_widths)`.

Without `particle_events`, `fit` builds the charge list from the events in the row-summed dark stack alone, and warns. That list is short, so a large event is only partly removed.

## Corrected and detected columns

`correct(..., return_info=True)` also returns `info.corrected_mask`, the pixels or columns whose value changed. In an image, almost every lit pixel of a corrected column changes, most of them by very little. The detected pixels alone come from `clean_image(raw, background, model, config=ImageConfig(gain_e_per_adu=0.7), return_details=True)`. The background and the model come from `calibrate_image`, with the same gain. `details["detected_support"]` holds one value for each lit pixel, and `model.support_y` and `model.support_x` give the rows and columns of these pixels. For row-summed spectra the paper also counts columns as detected that are likely part of an event but are left as measured. `clean_spectrum` returns these, and the bright bands, where the masked-baseline branch decides:

```python
from racer_raman import calibrate_spectrum_dark, clean_spectrum

dark = calibrate_spectrum_dark(
    dark_1s, exposure_ms=1000, particle_events=events, event_rate=rate
)
corrected, details = clean_spectrum(
    raw - dark.master_adu, dark.variance_adu2, dark.particle_calibration,
    gain_e_per_adu=0.7, return_details=True,
)
detected, bright_bands = details["mask"], details["band_mask"]
```

`corrected` has the dark level subtracted.

## Uncertainty

`info.variance_adu2` holds one value per detector column, in ADU squared.

- **RACER-1D**: the noise variance of the measurement plus the uncertainty of the particle charge in that column. That uncertainty is never taken smaller than what remains of the excess once the estimated charge is removed. The variance takes no credit for the averaging with neighboring columns that a corrected value receives. It is not raised where the correction saw no event, and it is `nan` on bright bands, where the correction decides by a threshold and has no probability to build a variance from.
- **RACER-2D**: the variance of `info.extracted_spectrum_adu`, the profile-weighted estimate of the optical signal in each column. This spectrum is not cut at zero, so noise makes some values negative where there is little light. The variance takes the weight of each pixel in the final fit as known: it grows where pixels are left out or count less, but carries no term for a wrong decision. It is infinite where the correction abstained, and there the extracted spectrum is not corrected.

## Examples

- [RACER-2D, image readout](https://github.com/JasonYu1/racer-raman/blob/main/notebooks/racer-2d.ipynb)
- [RACER-1D, batch row-summed spectra](https://github.com/JasonYu1/racer-raman/blob/main/notebooks/racer-1d.ipynb)

Measured closed-shutter and polystyrene Zarr data are included under [data](https://github.com/JasonYu1/racer-raman/tree/main/data).

## License

MIT. See [LICENSE](https://github.com/JasonYu1/racer-raman/blob/main/LICENSE).
