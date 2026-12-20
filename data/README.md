# Demonstration data

All values are measured detector data. No peaks or particle events are
generated for the examples.

## Image Zarr stores

- `image/closed_shutter_2000ms.zarr` contains 1,000 measured dark frames.
- `image/open_shutter_polystyrene_2000ms.zarr` contains 100 measured
  open-shutter polystyrene frames. Frame 67 is the held-out measurement and has
  a natural event at detector row 16, column 1605.

Both stores contain raw `int32` ADU in `signal` with dimensions `(repeat,
detector_y, detector_x)`. They retain all 256 detector rows and global detector
columns 1568–1631. The coordinate arrays allow `read_image_zarr` to construct a
DataFrame indexed by experiment, exposure time, frame, and row.

## Row-summed Zarr stores

- `spectrum/closed_shutter_1000ms_fvb.zarr` contains 1,000 measured dark
  spectra.
- `spectrum/open_shutter_polystyrene_1000ms_fvb.zarr` contains 1,000 measured
  open-shutter polystyrene spectra. Frame 42 is the held-out measurement and has
  a natural event at detector columns 463–464.

Both stores contain raw `int32` ADU in `signal` with dimensions `(repeat,
detector_x)` and preserve global detector columns 0–1999. `read_spectrum_zarr`
constructs a DataFrame indexed by experiment, exposure time, and frame.

## Projected particle events

- `spectrum/projected_particle_events.npz` holds 2,465 particle events measured
  by `project_image_events` in the eight full-detector image-mode
  closed-shutter stacks of the deposited raw data
  (https://doi.org/10.5281/zenodo.24208018): exposures from 100 ms to 20 s,
  7,000 frames in all. Those stacks are too large to include here.

`column_charges_adu` holds the 8,505 per-column charges in ADU and
`event_widths` the number of detector columns each event crossed.
`ProjectedEvents(column_charges_adu, event_widths)` rebuilds the measurement.

`library_event` marks the 1,251 events (4,276 charges) from which the results
reported in the paper built the particle charges. The other 1,214 were held
out, and the test events were drawn from them. A benchmark that takes its
test events from this file must therefore build its charges from the marked
events alone:

```python
keep = saved["library_event"]
library = ProjectedEvents(
    saved["column_charges_adu"][np.repeat(keep, saved["event_widths"])],
    saved["event_widths"][keep],
)
```

Those results took the event rate from a line fitted to row-summed dark stacks
at six exposures, 100 ms to 5 s:
`EventRate(0.0, 0.02680696758692799, 0.00010473397570171764, detector_columns=2000)`.
The line was fitted on the 4,773 calibration frames of those stacks, the rest
being held out for testing; `fit_event_rate` on all 6,000 frames gives a slope
of 0.0278.
Only the 1 s stack is included here, so the example measures the rate in that
stack instead: 0.028 events per frame, against 0.0268 from the line.

## Sanitization

The image stores are exact detector crops, and the row-summed stores are exact
copies of the corresponding source arrays. Acquisition timestamps, local paths,
stage coordinates, instrument-control identifiers, and unrelated metadata are
omitted.

These excerpts are included at the repository owner's direction.
