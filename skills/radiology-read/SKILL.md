---
name: radiology-read
description: Read a radiology study with radion's instruments. Use when the task is to look at an exam, find something in it, measure it, or write a report about it, and a radion MCP server is connected. Covers the search pattern per exam type, when to use marks, and when to stop and refuse.
---

# Reading a study with radion

radion is a deterministic harness: it renders, navigates, measures and segments,
and it checks every claim you make. You choose the tools and write the sentences;
the code does the geometry. This skill is the method. It is not medical advice and
radion does not diagnose.

Two rules come before anything else:

1. **Never type a number you did not measure.** A distance comes from
   `measure_distance`, a volume from `measure_mask`, a ratio from `measure_ratio`
   built on measurements. `draft_report` rejects a unit-bearing number that
   matches no measurement, so a typed number is wasted work.
2. **Never write "normal".** A quiet study lists what was not checked.

## 1. Check what you have

```
list_studies                     -> what is there
get_study(study_uid)             -> modality, data class, latest bundle id
list_series(study_uid)           -> spacing, slices, role, plane
get_acquisition(study_uid)       -> thickness, kernel, kVp, contrast, MR parameters
classify_series(study_uid)       -> contrast phase or sequence, with reasons
check_quality(study_uid)         -> spacing, slice gaps, truncation, coverage
get_dose(study_uid)              -> CTDIvol and DLP, or "not recorded"
```

Read the answers before you look. If `check_quality` says `no_spacing`, no length
can be reported: stop and say so. If a protocol field is `recorded: false`, it is
not zero — it is absent.

## 2. Overview before detail

```
render_view(study_uid, montage_start=..., montage_stop=..., montage_count=9, window=...)
```

Nine numbered slices in one image beats twenty calls. Pick the window for what
you are looking at: `lung`, `soft_tissue`, `mediastinum`, `bone`, `brain`, or
`c:w` for an explicit centre and width. Then go to a plane when the axial view
does not answer the question:

```
render_view(study_uid, plane="coronal")     # or sagittal
render_view(study_uid, slab_mode="mip", slab_thickness_mm=10)   # vessels and nodules
render_view(study_uid, slab_mode="minip", slab_thickness_mm=5)  # airways
```

## 3. Search systematically

Follow the template for the exam type. `get_template(exam_type)` returns the
sections and the checks each one requires. Do not invent your own order: the
template exists so two reports about two patients are comparable.

- Chest CT: technique, lungs and pleura, mediastinum and vessels, chest wall,
  impression.
- Chest radiograph: technique (projection, rotation, inspiration), lungs, pleura,
  heart and mediastinum, bones and soft tissues, impression.

For each section: render, look, and record what you saw and what you did not.

## 4. Point precisely, then measure

Exact pixel coordinates are the weak joint between "the model sees" and "the
service measures". Do not guess them.

```
render_view(study_uid, marks_mm=[[x, y, z], [x, y, z]])
  -> descriptor.marks = [{mark_id, label, point_mm, pixel, on_this_view}]
measure_distance(study_uid, mark_ids=["mark_1", "mark_2"], view_id=...)
```

- A mark whose `on_this_view` is false is on another slice or outside the crop:
  fix the request, do not measure it.
- `grid_mm` draws a labelled millimetre grid; name a cell, then
  `render_view(study_uid, zoom_on="B3")` to refine.
- `zoom_on="mark_2"` re-renders around a mark at higher resolution. Patient
  coordinates stay in patient space through every step.

To outline something:

```
segment_region(study_uid, hu_min=-250, hu_max=250, seed_mm=[...])   # CT, region growing
segment_threshold(study_uid, min=-950, max=-700, bbox_mm=[...])     # no model
segment_shape(study_uid, "ellipse", [{slice_index, points}])        # drawn by you
edit_mask(study_uid, "grow", [mask_id], radius_mm=2)                # refine an outline
render_view(study_uid, overlay_mask_id=mask_id)                     # verify it
```

Overlay the mask and look at it before you measure it. A wrong outline measured
precisely is still wrong.

## 5. Measure with the right instrument

| Question | Tool |
|---|---|
| How far apart are two points | `measure_distance` |
| Longest diameter and the perpendicular | `measure_bidimensional` |
| Volume, equivalent diameter, centroid | `measure_mask` |
| Area on one slice | `measure_area` |
| Angle | `measure_angle` |
| Mean density, SD, percentiles inside a region | `measure_roi` |
| Distribution, or the share below a threshold | `measure_histogram` |
| One value at one point | `measure_probe` |
| Enhancement over time (series with `n_phases` > 1) | `measure_time_curve`; read `list_series` first for `n_phases` |
| Widths and edges along a line | `measure_profile` |
| Change between two exams | `measure_change` |
| A ratio with both inputs kept | `measure_ratio` |
| A published formula | `calculate` |

`list_calculators()` says what exists, what it takes and where the formula comes
from. Every calculator takes measurement ids, never typed numbers.

A measurement returns a `measurement_id`. That id is what a finding and a report
line cite.

## 6. Record, then report

```
propose_finding(study_uid, concept={...}, measurement_ids=[...], view_refs=[...])
draft_report(study_uid, lines=[{text, section, measurement_ids, view_refs}])
```

- A finding needs a measurement, a view or an observation behind it. Without one
  it is rejected, and the rejection tells you what to add.
- Your opinion is `derivation=predicted` with a non-probabilistic confidence. It
  is never a calibrated probability.
- Every number in a report line with a unit must match a measurement on that
  line.

Before you submit: `get_template` for the exam type, one section per body area,
and a line in each stating what was not checked. `list_measurements` shows the
table you are citing.

## 7. Stop

Stop when the template's sections are covered, or when the budget runs out. Say
what you did, what you measured, and what you did not check. A short honest
report beats a long invented one.

If a tool refuses, read the error. Every refusal carries a code, what is missing,
and which tool supplies it. `no_spacing` means no lengths. `wrong_modality` means
the tool does not apply here. `not_in_run_mode` means a hint is not allowed in
this benchmark mode. `restricted_study` means the operator has not opted in.

## Benchmarks

In a benchmark run, `start_task` binds every later call to one run. In
`no_hints` mode `find_landmarks`, `get_evidence` and `measure_mask` are refused:
that is the point, so measure from the pixels rather than from a detector's
opinion. Answer with `submit_answer`, and cite a `measurement_id`, a mark's
`point_mm`, a `mask_id` or a report id.
