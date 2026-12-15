---
name: chest-ct-systematic
description: Systematic chest CT read. Use for any volumetric chest CT. Overview first, then measure every lesion the evidence flags, then a report that says what was checked and what was not.
author: radion
version: "1"
---

# Systematic chest CT

This is the method the scripted baseline follows, written out so you can read it,
copy it and change it. It is not medical advice and radion does not diagnose:
you choose the tool calls, the code does the geometry, and every claim you make
has to cite what produced it.

## 1. Check what you have before you look

```
get_study(study_uid)         -> modality, data class, latest bundle id
get_acquisition(study_uid)   -> thickness, kernel, kVp, contrast
check_quality(study_uid)     -> spacing, slice gaps, truncation, coverage
```

If `check_quality` reports `no_spacing`, no length can be reported at all: stop
and say so, rather than guessing a scale.

## 2. Overview before detail

```
render_view(study_uid, montage_start=0, montage_stop=<last slice>,
            montage_count=9, window="lung", out_size=512)
render_view(study_uid, slice_index=<middle slice>, window="lung", out_size=512)
```

Pick the window from the request, not from habit: `lung` for a full read,
`mediastinum` when the question is about the aorta, heart or vessels, `bone`
when it is the spine or the ribs.

## 3. Read the evidence as a worklist, not as a conclusion

```
get_evidence(study_uid)
```

Measure each `present` finding where the evidence supports a measurement. Keep
the report limited to the observations and views you reviewed.

## 4. One lesion, one measurement

For each present finding that has a mask on its primary observation:

```
measure_mask(study_uid, observation_id=...)      -> centroid_mm, centroid_voxel,
                                                    equivalent_diameter_mm, volume_mm3
measure_bidimensional(study_uid, observation_id=...)  -> long_mm, short_mm
measure_roi(study_uid, observation_id=...)            -> mean, sd, percentiles
```

Two findings whose centroids are within 5 mm are one lesion: measure it once and
say so once. Then look at it before you write about it:

```
render_view(study_uid, slice_index=round(centroid_voxel[0]), center_mm=centroid_mm,
            size_mm=[side, side],              # side = 3.2 x equivalent diameter,
                                               # clamped to 60..120 mm
            window="lung", overlay_observation=observation_id,
            marks_mm=[centroid_mm], out_size=512)
```

A crop without context is a picture of a lesion you cannot place; the 3.2x side
is there so the reader can see the surroundings.

## 5. Say it once, in the shape the report expects

```
propose_finding(study_uid, concept=..., presence="present",
                evidence_refs=[finding_id, observation_id],
                view_refs=[crop_view_id], measurement_ids=[...],
                text="<concept> on slice N: L mm x S mm in-plane
                      (D mm eq. diameter, V mm3).")
```

- The sentence carries the numbers the tools returned, nothing else.
- At most six claims per read: past that, stop and name the budget in the report.
- Describe findings without masks qualitatively and cite their evidence grade.

## 6. A quiet study is still a read

When no lesion is flagged, measure rather than assert:

```
measure_roi(study_uid, center_mm=<parenchyma at column 0.35 x cols,
                                   row 0.5 x rows, middle slice>,
            radius_mm=12)
```

and write one impression line with that mean and its unit, plus: "Unchecked
structures require visual review."

## 7. Finish with the report

```
draft_report(study_uid, lines=[
  {section: "lungs", text: ..., view_refs: [...], measurement_ids: [...]},
  {section: "impression", text: ..., view_refs: [...], measurement_ids: [...]},
])
```

One line per lesion in `lungs`, one summary line per lesion in `impression`, and
the honest line for everything nobody checked. Never write "normal".
