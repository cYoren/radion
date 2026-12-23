# Tool contracts

Status: current. Owner: binding behaviour, refusals and returns for unbuilt tools; code owns signatures of existing tools. Last verified: 2026-12-23 (head read in docs cleanup batch 2, not re-verified line by line against code or live systems). Supersedes: none recorded. Expiry: review when a contracted tool ships, then code and tests own it; index entry in `docs/README.md` (integration docs: `../README.md`).

Implementation contract for every tool in `docs/TOOL-CATALOGUE.md` that does
not exist yet. Parameter names may be adjusted to match the code style;
**behaviour, refusals and what is returned are binding**. The 15 existing tools
keep their signatures (`src/radion/mcp/tools.py`).

## Conventions

- **First argument is `study_uid`**, as today. Inside a benchmark run the
  session's open `run_id` is attached to every call automatically.
- **Points** are `[a, b, c]` with `frame: "patient" | "voxel"`. Patient is
  millimetres in the DICOM patient system. Voxel order is exactly what
  `domain/geometry.py` uses today (slice index first). Do not introduce a
  second order. Anywhere a point is accepted, a `mark_id` is accepted instead.
- **References** are opaque ids scoped to the study and session, as
  measurement ids already are: `view_id`, `measurement_id`, `mask_id`,
  `mark_id`, `path_id`, `registration_id`, `job_id`.
- **Every result carries provenance**: tool id and version, input digest,
  source SOP instances, and for model-backed tools the weights digest.
- **Measurements are computed in patient space from the original volume**,
  never from the pixels of a rendered or reformatted image.
- **Model-backed and slow tools** may return `{job_id, status: "running"}`.
  `get_job(job_id)` returns the status and, when done, the normal result.
- **Limits**: image side 512 px by default, 1024 max; montage 16 tiles max;
  arrays returned inline 64 values max.

### Errors

A refusal is a tool error (`isError`) with this body, so the agent can recover:

```json
{"code": "no_spacing", "message": "This series has no pixel spacing, so no length can be reported.",
 "missing": ["PixelSpacing"], "try": ["measure_angle", "measure_ratio"]}
```

| Code | When |
|---|---|
| `no_spacing` | a length, area or volume was asked for without trustworthy spacing |
| `no_calibration` | HU, SUV or ADC asked for without the tags that define it |
| `wrong_modality` | the tool or calculator does not apply to this study |
| `out_of_volume` | a point or box lies outside the series |
| `unknown_ref` | an id that does not exist in this study and session |
| `needs_toolset` | the tool belongs to a toolset that is not enabled |
| `not_in_run_mode` | a hint tool was called in a no-hints benchmark run |
| `restricted_study`, `burned_in_text` | ADR 0014 |
| `writes_disabled` | a write tool without `RADION_MCP_ALLOW_WRITES` |
| `budget_exceeded` | the run's call, image or time budget is spent |
| `model_unavailable` | weights not installed; names the fallback tool |

## Toolsets

```
list_toolsets() -> [{name, tools, enabled}]
enable_toolset(name) -> {enabled}        # server then announces the changed tool list
```

`RADION_MCP_TOOLSETS=core,anatomy` sets the starting sets. `core` cannot be
disabled. Sets: `core`, `anatomy`, `vascular`, `compare`, `functional`,
`benchmark`.

## Study and context

```
get_acquisition(study_uid, series_uid=None)
  -> [{series_uid, fields: {name: {value, tag}}}]
     # slice thickness, spacing, kernel, kVp, contrast agent and phase, MR: TR, TE, field strength, sequence name
classify_series(study_uid)
  -> [{series_uid, role, reasons: [...]}]
     # role: non_contrast | arterial | portal_venous | delayed | T1 | T2 | FLAIR | DWI | ADC | localizer | other | unknown
get_dose(study_uid)
  -> {ctdi_vol_mgy, dlp_mgy_cm, source: "dose_report" | "tags" | null}
check_quality(study_uid, series_uid=None, expected_region=None)
  -> [{check, status: "pass" | "warn" | "fail" | "not_checked", detail}]
     # checks: coverage of expected_region, field-of-view truncation, irregular spacing, missing slices
```

Rules: a role is `unknown` rather than guessed. `get_dose` never estimates.

## 4D series, probe and MPR (Aperture study, `docs/APERTURE-STUDY.md`)

A series is 4D when every slice position repeats the same number of times.
Ingest orders the repeats by the first tag that separates all of them:
TemporalPositionIdentifier, TriggerTime, AcquisitionNumber, AcquisitionTime,
ContentTime, then instance order (the last is reported as `ordered_by` and is
unverified). Uneven repeats are refused. `list_series` adds `n_phases` and, on
the active series, `phases: {count, ordered_by, time_unit (s|ms), times (offsets
from phase 0), slices_per_phase}`.

```
render_view(..., phase=None, plane="mpr", point_mm=None)
    phase     index into the series' phases; refused on a single-phase series
    plane=mpr axial + coronal + sagittal tiles through point_mm (default: centre);
              each tile has its own view_id; no slab, no montage
measure_probe(study_uid, point_mm, series_uid=None, phase=None, view_id=None)
    -> measurement: value + unit, voxel; refused outside the volume
measure_time_curve(study_uid, mask_id | center_mm + radius_mm, direction="up", series_uid=None)
    -> measurement: mean and sd per phase, baseline, peak, peak_phase, peak_change,
       peak_change_percent (uncalibrated signal only), time_to_peak, slope_to_peak,
       washout_fraction, area_under_change; direction "down" finds the dip
```

Determinism: same inputs, same ids. Refusal: a series with no time axis, a point
outside the volume, a phase out of range. `measure_time_curve` never labels
the curve (no "type I/II/III"): that is a calculator's job, with a published rule.

## See: `render_view` additions

New optional parameters, all combinable with the existing ones:

```
series_uid      which series (default: the primary one)
plane           "axial" | "coronal" | "sagittal" | "oblique"       (default axial)
position_mm     position of the plane along its normal (alternative to slice_index)
oblique         {origin_mm, normal} | {points_mm: [p1, p2, p3]}
slab            {mode: "mip" | "minip" | "mean", thickness_mm}
montage         {start, stop, count}        # slice indices or mm; count <= 16; one image, numbered tiles
compare         {series_uid} | {study_uid, registration_id}
overlay_mask    mask_id
marks           "none" | "candidates" | [points]   # numbered on the image
grid_mm         step of a labelled grid, or null
zoom_on         mark_id | grid cell label           # re-render centred there
curved          path_id                             # reformat along a centerline (T3)
```

Descriptor additions: `plane`, `normal`, `slab`, `tiles: [{index, slice_index}]`,
`marks: [{mark_id, label, point_mm}]`, `grid: {origin_mm, step_mm}`,
`interpolation`.

Rules:

- Reformats use trilinear interpolation and say so in the descriptor.
- `marks: "candidates"` draws the evidence compiler's landmarks. It is a hint
  and is refused in a no-hints run. Agent-supplied points and the grid are
  always allowed.
- A mark id resolves to the patient-space point in the descriptor, exactly.
- `compare` across studies requires a `registration_id`; across series it
  requires the same frame of reference, otherwise `wrong_modality`-style
  refusal naming the reason.

## Navigate

```
list_structures() -> [names]                                  # what locate/segment_anatomy know
locate_anatomy(study_uid, structure)
  -> {structure, mask_id, centroid_mm, bbox_mm, slice_range, model, weights_digest}
label_vertebrae(study_uid) -> [{level, centroid_mm}]
map_point(study_uid, point, from_series, to_series) -> {point_mm, voxel, in_bounds}
find_extreme(study_uid, mask_id, what, plane="axial")
  -> {slice_index, point_mm, value}
     # what: largest_section | max_value | min_value
```

`locate_anatomy` and `label_vertebrae` return `model_unavailable` without the
anatomy model; they never fall back to a guess.

## Measure

All return a `measurement_id`, value, unit, endpoints or region in both frames.

Value units follow the series, from one rule: Hounsfield units (`HU`) on CT, `value`
on a projection radiograph (no calibration tag), and arbitrary units (`a.u.`) on
any other modality, such as an MR signal. `measure_roi`, `measure_profile`,
`measure_histogram`, `measure_probe` and `measure_time_curve` all report this same
unit; a calculator that needs HU refuses a series that has none.

```
measure_bidimensional(study_uid, mask_id=None, points=None, plane="axial", slice_index=None)
  -> {long_mm, short_mm, long_endpoints, short_endpoints, slice_index}
measure_cobb(study_uid, line1, line2, view_id)      -> {degrees}
measure_profile(study_uid, p1, p2, width_mm=0)
  -> {length_mm, min, max, mean, edges_mm: [...], fwhm_mm | null, samples: [<=64]}
measure_histogram(study_uid, mask_id, below=None, above=None)
  -> {voxels, volume_mm3, mean, sd, percentiles: {5,25,50,75,95}, fraction_below, fraction_above}
trace_centerline(study_uid, start, end, mask_id=None) -> {path_id, length_mm, points: [<=64]}
measure_vessel(study_uid, path_id, at_mm=None, segment_mm=None, reference_segment_mm=None)
  -> {min_diameter_mm, max_diameter_mm, area_mm2, position_mm, narrowing_percent | null}
measure_length_curved(study_uid, path_id=None, points=None) -> {length_mm}
measure_change(before_measurement_id, after_measurement_id)
  -> {absolute, percent, interval_days | null, doubling_time_days | null}
```

Definitions (binding):

- **Bidimensional**: on the slice where the in-plane extent of the mask is
  largest (or `slice_index` if given), `long` is the longest in-plane diameter
  and `short` is the longest diameter perpendicular to it on the same slice.
  With `points`, the first two define long and the next two short; the tool
  reports the angle between them and refuses if it is more than 10° from
  perpendicular.
- **Cobb**: the acute angle between the two lines, projected into the plane of
  `view_id`.
- **Profile**: `edges_mm` are positions of maximum gradient; `fwhm_mm` only
  when the profile has a single peak.
- **Vessel**: diameters are taken in the plane perpendicular to the centerline.
  `narrowing_percent = (1 - d_min / d_reference) * 100`, where the reference is
  the mean diameter over `reference_segment_mm`.
- **Change**: the two measurements must be the same kind and unit.
  `interval_days` comes from the two studies' acquisition dates and only the
  interval is returned, never a date. Doubling time is returned only for two
  volumes with a known interval:
  `interval_days * ln(2) / ln(V_after / V_before)`.

## Segment

All return `{mask_id, measurement_id}` (the measurement is the mask's volume,
diameter, centroid and bbox, as `measure_mask` gives).

```
segment_threshold(study_uid, min, max, bbox_mm=None, within_mask_id=None, connected_to=None)
segment_shape(study_uid, shape, slices, interpolate=True)
   # shape: "ellipse" | "polygon"; slices: [{slice_index, points}]
edit_mask(study_uid, op, mask_ids, radius_mm=None)
   # op: union | intersect | subtract | grow | shrink | keep_largest | fill_holes
segment_point(study_uid, point=None, bbox_mm=None, series_uid=None)       # T2, promptable model
segment_anatomy(study_uid, structure)                                     # T2
```

Rules: an empty result is an error, not an empty mask. `grow` and `shrink` take
millimetres and honour anisotropic spacing. `segment_point` falls back to
`segment_region` on CT when the model is absent and says so in the provenance;
on other modalities it returns `model_unavailable`.

## Compare

```
register_studies(fixed_study_uid, moving_study_uid, mode="rigid")
  -> {registration_id, residual_mm, method, transform_digest}
match_lesions(registration_id, max_distance_mm=10)
  -> {pairs: [{before, after, distance_mm}], new: [...], resolved: [...]}
```

`residual_mm` is the mean distance between corresponding bony landmarks or
surface points after alignment, and its definition is stated in the result.
Above a stated limit the tool returns the registration with `usable: false`.
The caller must supply both studies; radion does not search for a prior.

## Calculate

```
list_calculators() -> [{name, version, inputs: [{role, kind, unit}], output, source}]
calculate(name, inputs, version=None)
  -> {measurement_id, result, unit | category, formula, inputs, source, version}
```

`inputs` maps each role to a `measurement_id`. A typed number is rejected.
The result is itself a measurement, so a report can cite it.

| Calculator | Formula (binding) |
|---|---|
| `ellipsoid_volume` | `π/6 × a × b × c` |
| `volume_doubling_time` | `interval_days × ln 2 / ln(V2 / V1)` |
| `sum_of_diameters` | sum of target diameters; percent change against a baseline sum and against the smallest previous sum |
| `response_category` | from the two percent changes of `sum_of_diameters` and the absolute change, using the published response criteria; thresholds entered from the source at review |
| `cardiothoracic_ratio` | maximum transverse cardiac width / maximum inner thoracic width, frontal radiograph |
| `ventricular_width_ratio` | maximum frontal horn width / maximum inner skull width on the same slice |
| `low_attenuation_percent` | share of lung-mask voxels below a threshold (default −950 HU, parameter) |
| `liver_spleen_attenuation` | liver mean HU − spleen mean HU, and their ratio, non-contrast CT only |
| `pa_aorta_ratio` | main pulmonary artery diameter / ascending aorta diameter at the same level |
| `adrenal_washout` | absolute `(E − D) / (E − U) × 100`; relative `(E − D) / E × 100`; U unenhanced, E enhanced, D delayed HU |
| `calcium_score` | per lesion per slice: area × density weight (1 for 130–199 HU, 2 for 200–299, 3 for 300–399, 4 for ≥ 400), summed; refuses contrast or non-gated series |
| `vertebral_attenuation` | mean HU of a trabecular ROI at a labelled level |
| `body_composition_l3` | muscle and fat cross-sectional areas at L3 by HU range inside the anatomy masks; ranges are parameters with sourced defaults |
| `organ_volume` | mask volume in mL |
| `stone_burden` | count, largest diameter, total volume and mean HU of stone masks |

Every calculator checks modality, series role and units before computing and
refuses with `wrong_modality` or `no_calibration`. Interpretation thresholds
(what counts as enlarged, positive, progressive) are **not** in this file: they
are entered from the cited source during the physician review and stored with
the calculator version.

## Reference

```
lookup_reference(study_uid, quantity, measurement_id=None)
  -> {range: {low, high}, unit, population, source, version, position: "below" | "within" | "above" | null}
   | {available: false}
```

Age band and sex are read from the study inside the service and are never
returned. Tables live in `src/radion/reference/*.yaml`, one file per quantity,
each row with its source and its reviewer.

## Record and report

```
list_measurements(study_uid, run_id=None) -> [{measurement_id, kind, value, unit, view_id, cited_by}]
save_key_image(study_uid, view_id, measurement_ids=None) -> {key_image_id}          # write
get_template(exam_type, language="en") -> {sections: [{id, title, required_checks: [...]}]}
export_annotations(study_uid, measurement_ids=None, mask_ids=None)                    # write
  -> {sr_instance_uid, seg_instance_uids, stored: bool}
```

`export_annotations` reuses `src/radion/export/dicom_objects.py`. It refuses
for studies that did not come from DICOM (for example an imported NIfTI).
Templates are YAML in `src/radion/templates/<exam_type>.<lang>.yaml`; a
template lists what must be checked, so `draft_report` can state what was not.

## Done criteria for each tool

1. A determinism test: two calls, identical output and digest.
2. A refusal test for each error code the tool can return.
3. A tool description that states frames, units and what it refuses.
4. A phantom or public task family that scores it, with the oracle baseline
   inside tolerance (`docs/BENCH-SPEC.md`).
5. A row in `docs/LICENSES-DEMO.md` if it loads weights.
