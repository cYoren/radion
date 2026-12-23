# Tool catalogue: a complete instrument set for radiology

Status: current. Owner: which tools exist or are planned, by tier; TOOL-CONTRACTS.md owns behaviour of unbuilt tools. Last verified: 2026-12-23 (head read in docs cleanup batch 2, not re-verified line by line against code or live systems). Supersedes: none recorded. Expiry: review when a tool is added, removed or changes tier; index entry in `docs/README.md` (integration docs: `../README.md`).

The target surface of the agent harness. `docs/AGENT-HARNESS-BRIEF.md` says why
and in what order; this file says **which tools**, so that an agent, or a
radiologist working through one, has what a reading workstation offers and
more: everything measured, nothing eyeballed, every number traceable.

Status: ✅ exists today · T1–T4 = build tier (see "Build order").
Parameters, return values, refusals and formulas are in `docs/TOOL-CONTRACTS.md`.

## The sufficiency test

The set is sufficient when every step of a real read has a tool. This is the
checklist to design against:

| A radiologist does this | Tools |
|---|---|
| Checks what was scanned and how | `get_study`, `list_series`, `get_acquisition`, `get_dose`, `check_quality` |
| Scrolls, windows, zooms | `render_view` (slice, window, crop, montage) |
| Looks in other planes, thick slabs | `render_view` (plane, oblique, MIP / MinIP / mean slab) |
| Compares series, phases, sequences | `render_view` (compare), `map_point` |
| Finds an organ or level | `locate_anatomy`, `label_vertebrae`, `find_landmarks` |
| Points at something | marks, grid, zoom by reference |
| Measures size, angle, density | `measure_distance`, `measure_bidimensional`, `measure_angle`, `measure_cobb`, `measure_area`, `measure_roi`, `measure_profile`, `measure_histogram` |
| Outlines a lesion or an organ | `segment_region`, `segment_threshold`, `segment_point`, `segment_anatomy`, `edit_mask` |
| Gets a volume | `measure_mask` |
| Measures a vessel properly | `trace_centerline`, `measure_vessel` |
| Compares with the previous exam | `register_studies`, `match_lesions`, `measure_change` |
| Applies a formula or a category | `calculate` |
| Checks against normal | `lookup_reference` |
| Saves key images and annotations | `save_key_image`, `export_annotations` |
| Writes the report | `get_template`, `propose_finding`, `draft_report`, `list_measurements` |

The last column of quantification is where this helps a trained radiologist
most: volumes, body composition, doubling times and response sums are accurate
by hand but too slow to do on every study. Here they cost one call.

## Design rules

1. **Few verbs, many modes.** Capability grows by parameters and by named
   calculators, not by tool count. An agent picks badly from a hundred tools.
   Target: about 45 tools in total, at most 25 visible at once.
2. **Toolsets.** `core` is always on. `anatomy`, `vascular`, `compare`,
   `functional` and `benchmark` are switched on per study or task, so the
   visible list stays short.
3. **Deterministic, or it does not ship as an instrument.** Same input, same
   output, same digest. A model-backed tool (segmentation, anatomy) pins its
   weights digest and reports it in the provenance.
4. **Ids in, ids out.** Tools take points, marks, masks and measurement ids,
   and return ids. A number typed by the agent is never an input to a
   calculator or a report.
5. **Coordinates are spelled out** in every tool description: patient mm vs
   voxel, 0-based slice index, which series. One conversion point in
   `domain/geometry.py`.
6. **Refuse rather than mislead.** No pixel spacing, no millimetres. No
   attenuation calibration, no HU. Wrong modality for a calculator, an error
   that says why.
7. **Every tool is scored.** A tool is done when a benchmark task family uses
   it and the oracle baseline is within tolerance (brief, non-negotiable 4).

## 1. Study and context (`core`)

| Tool | Does | Status |
|---|---|---|
| `list_studies` | recent studies with modality, data class and latest bundle ID | ✅ |
| `get_study` | metadata, classification with reasons, coverage, evidence | ✅ |
| `list_series` | spacing, slices, role | ✅ |
| `get_acquisition` | protocol per series: slice thickness, kernel, kVp, contrast and phase, MR sequence parameters; each with the tag it came from | T1 |
| `classify_series` | role of each series: contrast phase, or T1 / T2 / FLAIR / DWI / ADC, with recorded reasons | T1 |
| `get_dose` | CTDIvol and DLP where the study records them; "not recorded" otherwise | T1 |
| `check_quality` | coverage of the expected anatomy, field-of-view truncation, irregular spacing, missing slices | T1 |

## 2. See (`core`)

One tool, `render_view`, with modes. It always returns an image plus a
descriptor (patient-space bbox, source instances, spacing, window, scale bar,
digest).

| Mode | Does | Status |
|---|---|---|
| slice, window preset or `c:w`, crop in mm, mask overlay | the basic view | ✅ |
| `plane`: axial, coronal, sagittal | multiplanar reformat | T1 |
| `plane`: mpr, with `point_mm` | axial, coronal and sagittal tiles through one point, one shared crosshair, each tile a citeable view | ✅ |
| `phase`: index in a 4D series | the same view at another time point; one window across phases | ✅ |
| `plane`: oblique through three points or along an axis | e.g. true short axis of a vessel or a vertebra | T1 |
| `slab`: MIP, MinIP, mean, with thickness in mm | vessels and nodules (MIP), airways (MinIP), noise (mean) | T1 |
| `montage`: N slices over a range in one image | the substitute for scrolling; one call instead of twenty | T1 |
| `compare`: two series or two studies, same anatomical position | phases, sequences, current vs prior | T1 (series), T3 (studies) |
| `marks`, `grid`, zoom by reference | pointing aids (brief, section 5) | T1 |
| `curved`: reformat along a centerline | vessels, spine | T3 |
| `fusion`: one series coloured over another | PET over CT, DWI over T2 | T4 |

## 3. Navigate (`core`, `anatomy`)

| Tool | Does | Status |
|---|---|---|
| `find_landmarks` | where the evidence compiler already found something | ✅ |
| `locate_anatomy` | a named structure → slice range, centroid, bbox | T2 |
| `label_vertebrae` | vertebral levels with centroids, so "L3" is a place | T2 |
| `map_point` | the same patient position in another series of the study | T1 |
| `find_extreme` | slice of largest cross-section of a mask; densest or least dense point in a region | T1 |

## 4. Measure (`core`, `vascular`)

Every measurement returns a `measurement_id`, the value with its unit, both
coordinate spaces and the view it was made on.

| Tool | Does | Status |
|---|---|---|
| `measure_distance` | two points, mm | ✅ |
| `measure_angle` | degrees at a vertex | ✅ |
| `measure_area` | mm² on a slice or over a mask | ✅ |
| `measure_roi` | mean, SD, min, max, percentiles in a region | ✅ |
| `measure_ratio` | two measured quantities, both kept | ✅ |
| `measure_mask` | volume, equivalent diameter, centroid, bbox | ✅ |
| `measure_bidimensional` | longest in-plane diameter and the longest perpendicular to it, from a mask or four points | T1 |
| `measure_probe` | value of one voxel at a patient point, with its unit (HU on CT, a.u. on MR, value on projection); refused outside the volume | ✅ |
| `measure_time_curve` | ROI mean per phase of a 4D series, with baseline, peak, time to peak, slope, washout and AUC; no classification, refused without a time axis | ✅ |
| `measure_cobb` | angle between two endplate lines | T1 |
| `measure_profile` | intensity along a line, with edge positions and full width at half maximum | T1 |
| `measure_histogram` | distribution inside a mask; share below or above a threshold | T1 |
| `trace_centerline` | centerline of a tubular structure between two points | T3 |
| `measure_vessel` | minimum and maximum diameter perpendicular to the centerline, at a point or along a segment; percent narrowing against a reference segment | T3 |
| `measure_length_curved` | length along a path or centerline | T3 |
| `measure_change` | two measurements of the same thing at two times → absolute and percent change, doubling time | T1 (given two ids) |

Quantities that need calibration from tags are part of `measure_roi`, and are
refused when the tags are missing: HU (CT), SUV (PET), ADC (diffusion). T4.

## 5. Segment (`core`, `anatomy`)

| Tool | Does | Status |
|---|---|---|
| `segment_region` | region growing from a seed, CT | ✅ |
| `segment_threshold` | intensity range inside a box or a parent mask | T1 |
| `segment_shape` | ellipse or polygon defined by marks, on one slice or interpolated across several | T1 |
| `edit_mask` | union, intersect, subtract, grow, shrink, keep largest part, fill holes | T1 |
| `segment_point` | mask from a point or a box on any modality (promptable model) | T2 |
| `segment_anatomy` | a named organ or structure | T2 |

Masks are stored content-addressed like every other artifact and can be
overlaid by `render_view`, so the agent, and the reviewer, can check an outline
before measuring it.

## 6. Compare over time (`compare`)

| Tool | Does | Status |
|---|---|---|
| `register_studies` | aligns two studies of the same patient; reports the residual error | T3 |
| `match_lesions` | pairs findings between the two, and lists what is new and what is gone | T3 |
| `measure_change` | see section 4 | T1 |

Finding a patient's earlier exam automatically is blocked by design (no
identifiers are stored). Comparing two studies that the caller hands over
together is not, and that is how task packs and a hospital worklist will use it.

## 7. Calculate and classify (`core`)

Two tools: `list_calculators` and `calculate(name, inputs)`. Inputs are
measurement ids. The output shows the formula, the inputs, the result and the
published source with its version.

| Calculator | Inputs | Tier |
|---|---|---|
| Ellipsoid volume | three diameters | T1 |
| Volume doubling time | two volumes and their dates | T1 |
| Response sums and category (sum of target diameters, percent change) | bidimensional measurements at two times | T1 |
| Cardiothoracic ratio | cardiac and thoracic widths | T1 |
| Ventricular width ratio | frontal horn and skull widths | T1 |
| Low-attenuation lung percentage | lung mask histogram | T1 |
| Liver-to-spleen attenuation | two ROIs | T1 |
| Pulmonary artery to aorta ratio | two diameters | T1 |
| Adrenal washout, absolute and relative | ROIs on three phases | T1 |
| Coronary calcium score | calcium masks on a gated non-contrast CT | T2 |
| Vertebral trabecular attenuation | ROI at a labelled level | T2 |
| Body composition at L3 | muscle and fat areas at the labelled level | T2 |
| Organ volumes and indices | anatomy masks | T2 |
| Stone burden | stone masks, size and attenuation | T2 |
| Follow-up and reporting categories for nodules and for organ-specific lesions | measured features | T3 |

Rules for calculators:

- **A source and a version on every one.** The published definition is cited in
  the output. When a guideline is revised, the calculator gets a new version
  and the old one stays callable.
- **Category systems need a licence check** before they are implemented: some
  are published under terms that restrict reuse. Record the outcome in
  `docs/LICENSES-DEMO.md`.
- **Clinical review before release.** Each calculator and each reference table
  is checked by a physician against its source, and the reviewer and date are
  recorded next to it.
- A calculator returns a number or a category. It never returns a diagnosis or
  a recommendation in its own words.

## 8. Reference (`core`)

| Tool | Does | Status |
|---|---|---|
| `lookup_reference` | normal range for a measured quantity given age, sex and modality, with the citation | T2 |

Pinned tables, each with its source. The tool answers "is 41 mm large for this
structure in this patient", with the range and where it comes from, and
"no reference available" when there is none. It does not interpret.

## 9. Record and report (`core`, writes gated)

| Tool | Does | Status |
|---|---|---|
| `get_evidence` | observations, findings, grades, coverage | ✅ |
| `propose_finding` | a finding, accepted only with a measurement, a view or an observation behind it | ✅ |
| `draft_report` | sectioned lines; numbers must match a measurement | ✅ |
| `list_measurements` | every measurement of the study or run as a table | T1 |
| `save_key_image` | marks a view as a key image for the report | T1 |
| `get_template` | the section structure for an exam type, so reports are complete and comparable | T1 |
| `export_annotations` | measurements and masks written as standard DICOM objects (SR and SEG, already produced by the pipeline), so a radiologist opens the agent's work in the viewer | T1 |

`export_annotations` is the bridge to people: what the agent measured appears
in OHIF on the images, and the console links each report sentence to it.

## 10. Benchmark (`benchmark`)

`list_tasks`, `start_task`, `submit_answer`, `get_scorecard` (brief, section 4).

## Build order

| Tier | What it needs | Tools | Lands with |
|---|---|---|---|
| **T1** | numpy and scipy only, already dependencies | reformats, slabs, montage, marks and grid, bidimensional, Cobb, profile, histogram, threshold and shape segmentation, mask editing, change, first calculators, acquisition, dose, quality, key images, measurement table, templates, annotation export | B0–B2 |
| **T2** | one anatomy segmentation model and one promptable model, each after a weights-licence and memory check | anatomy lookup, vertebra labels, organ and point segmentation, the calculators that depend on them, reference tables | B4 |
| **T3** | registration and centerline extraction (a library to choose, licence to confirm) | study registration, lesion matching, vessel tools, curved reformat, category calculators | after B5 |
| **T4** | modality-specific calibration | SUV, ADC, fusion; mammography and ultrasound when a customer asks | on demand |

T1 is large and needs no model, no GPU and no new dependency. It is most of
what makes the set feel complete, so it goes first, alongside the benchmark.

For T2, TotalSegmentator is already evaluated in `PROJECT_EVALUATION.md` and
declared as the optional `models` extra: permissive code and weights for its
main task, heavy at full resolution, usable in its fast mode on this hardware.
It is the default candidate for `locate_anatomy` and `segment_anatomy`.

Each tool is done when it has: a determinism test, a refusal test for the input
it cannot handle, a tool description that states its coordinate system, and a
task family that scores it.

## Not in the set

| Not included | Why |
|---|---|
| A "diagnose" or "detect disease X" tool as an instrument | detectors are hints from the evidence compiler; the instruments measure |
| A tool that returns a recommendation in free text | calculators return categories with a source; the agent and the human write the sentence |
| Anything that returns a number without a unit and a source geometry | it cannot be checked |
| Automatic search for a patient's earlier exams | no identifiers are stored (brief, "Prior studies") |
| Ultrasound cine tools | no frame of reference; a different platform (roadmap) |
