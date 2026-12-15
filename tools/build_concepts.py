#!/usr/bin/env python
"""Build/verify the frozen clinical concept registry.

Codes are never typed into application code by hand. This script holds the
candidate table, checks every entry against an authoritative source, and writes
``src/radion/data/concepts.json`` with per-entry verification metadata.

Verification backends (tried in order):
  1. ``pydicom.sr.codedict`` - offline copy of the DICOM PS3.16 controlled
     vocabulary (SNOMED subset, DCM, UCUM). Authoritative for anything DICOM uses.
  2. ``https://tx.fhir.org/r4`` - public FHIR terminology server, used to confirm
     SNOMED CT concepts that are not in the DICOM subset, and to fetch displays.

Run:  python tools/build_concepts.py [--offline]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "src" / "radion" / "data" / "concepts.json"

# key -> (system, code, intended display, why we need it)
CANDIDATES: dict[str, tuple[str, str, str, str]] = {
    # ---- findings -------------------------------------------------------
    "pulmonary_nodule": ("SCT", "786838002", "Nodule of lung", "core chest CT finding"),
    "solitary_pulmonary_nodule": ("SCT", "427359005", "Solitary nodule of lung", "reporting"),
    "pulmonary_emphysema": ("SCT", "87433001", "Pulmonary emphysema", "density quantification"),
    "ground_glass_opacity": ("SCT", "1217294009", "Ground glass opacity", "future ILD tools"),
    "pleural_effusion": ("SCT", "60046008", "Pleural effusion", "chest imaging findings"),
    # 287272002 is *also* used by pydicom's codedict for "Cardiomegaly", but
    # SNOMED CT's concept for cardiomegaly is 8186001; 287272002 is "Enlarged
    # septal foramen of heart". Verify at tx.fhir.org before changing.
    "cardiomegaly": ("SCT", "8186001", "Cardiomegaly", "chest imaging findings"),
    "pneumothorax": ("SCT", "36118008", "Pneumothorax", "chest imaging findings"),
    "lung_consolidation": ("SCT", "95436008", "Lung consolidation", "chest imaging findings"),
    # ---- anatomy --------------------------------------------------------
    "lung": ("SCT", "39607008", "Lung structure", "ROI / segment"),
    "left_lung": ("SCT", "44029006", "Left lung structure", "laterality"),
    "right_lung": ("SCT", "3341006", "Right lung structure", "laterality"),
    "lung_parenchyma": ("SCT", "113255004", "Structure of parenchyma of lung", "density"),
    "lobe_of_lung": ("SCT", "31094006", "Lobe of lung", "lobar analysis"),
    "left_upper_lobe": ("SCT", "44714003", "Upper lobe of left lung", "lobar analysis"),
    "right_upper_lobe": ("SCT", "42400003", "Upper lobe of right lung", "lobar analysis"),
    "left_lower_lobe": ("SCT", "41224006", "Lower lobe of left lung", "lobar analysis"),
    "right_lower_lobe": ("SCT", "266005", "Lower lobe of right lung", "lobar analysis"),
    "right_middle_lobe": ("SCT", "72481006", "Middle lobe of right lung", "lobar analysis"),
    "heart": ("SCT", "80891009", "Heart", "anatomy"),
    "aorta": ("SCT", "15825003", "Aorta", "anatomy"),
    "thoracic_aorta": ("SCT", "113262008", "Thoracic aorta", "anatomy"),
    "pulmonary_artery": ("SCT", "81040000", "Pulmonary artery", "PE tools"),
    "trachea": ("SCT", "44567001", "Trachea", "anatomy"),
    "vertebra": ("SCT", "51282000", "Vertebra", "anatomy"),
    # ---- DICOM SEG property categories (CID 7150) ------------------------
    "seg_cat_anatomical_structure": ("SCT", "91723000", "Anatomical Structure", "SEG category"),
    "seg_cat_morphologically_abnormal": ("SCT", "49755003", "Morphologically Abnormal Structure", "SEG category"),
    "seg_cat_tissue": ("SCT", "85756007", "Tissue", "SEG category"),
    # ---- measurement concepts -------------------------------------------
    "diameter": ("SCT", "81827009", "Diameter", "nodule size"),
    "length": ("SCT", "410668003", "Length", "distance"),
    "volume": ("SCT", "118565006", "Volume", "organ/nodule volume"),
    "area": ("SCT", "42798000", "Area", "cross-section"),
    "mean_attenuation": ("DCM", "112181", "Mean Attenuation Coefficient", "HU statistics"),
    "max_attenuation": ("DCM", "112180", "Maximum Attenuation Coefficient", "nodule density"),
    "sd_attenuation": ("DCM", "112183", "Standard Deviation of Attenuation Coefficient", "heterogeneity"),
    "threshold_attenuation": ("DCM", "112032", "Threshold Attenuation Coefficient", "-950 HU mask"),
    "voxel_volume_method": ("DCM", "126030", "Sum of segmented voxel method for volume", "volume method"),
    "tracking_identifier": ("DCM", "112039", "Tracking Identifier", "longitudinal tracking"),
    "referenced_segment": ("DCM", "121191", "Referenced Segment", "SR -> SEG link"),
    "finding": ("DCM", "121071", "Finding", "TID 1500"),
    # ---- units (UCUM) ---------------------------------------------------
    "mm": ("UCUM", "mm", "millimetre", "unit"),
    "cm": ("UCUM", "cm", "centimetre", "unit"),
    "mm3": ("UCUM", "mm3", "cubic millimetre", "unit"),
    "cm3": ("UCUM", "cm3", "cubic centimetre", "unit"),
    "percent": ("UCUM", "%", "percent", "unit"),
    "dimensionless": ("UCUM", "1", "dimensionless", "unit"),
    "hounsfield_unit": ("UCUM", "[hnsf'U]", "Hounsfield unit", "unit"),
    "second": ("UCUM", "s", "second", "timing"),
    # ---- genuinely local concepts ---------------------------------------
    # These are OUR composite judgements. There is no standard code for
    # "our emphysema severity bucket" and pretending otherwise would be worse
    # than naming it as local. They are namespaced so they can never be
    # mistaken for SNOMED.
    "laa_950": ("LOCAL", "radion.laa950", "Low-attenuation area below -950 HU", "emphysema quantification"),
    "laa_910": ("LOCAL", "radion.laa910", "Low-attenuation area below -910 HU", "emphysema quantification"),
    "hu_15th_percentile": ("LOCAL", "radion.hu15", "15th percentile of lung attenuation", "emphysema quantification"),
    "emphysema_severity": ("LOCAL", "radion.emphysema.severity", "Emphysema severity category", "grading"),
    "sphericity": ("LOCAL", "radion.sphericity", "Sphericity", "nodule morphology"),
    "nodule_candidate": ("LOCAL", "radion.nodule.candidate", "Nodule candidate (unconfirmed)", "candidate detection"),
    "technical_suitability": ("LOCAL", "radion.technical.suitability", "Technical suitability for 3D analysis", "quality"),
    "slice_thickness": ("LOCAL", "radion.slice.thickness", "Reconstructed slice thickness", "quality"),
    "lung_coverage": ("LOCAL", "radion.lung.coverage", "Anatomic coverage of the lungs", "quality"),
}


def lookup_offline(system: str, code: str) -> tuple[str, str] | None:
    from pydicom.sr.codedict import codes

    scheme = {"SCT": "SCT", "DCM": "DCM", "UCUM": "UCUM"}.get(system)
    if scheme is None:
        return None
    table = getattr(codes, scheme)
    for name in dir(table):
        if name.startswith("_"):
            continue
        entry = getattr(table, name)
        if getattr(entry, "value", None) == code and getattr(entry, "scheme_designator", None) == system:
            return (entry.meaning, "pydicom.sr.codedict")
    return None


def lookup_fhir(system: str, code: str) -> tuple[str, str] | None:
    url_system = {
        "SCT": "http://snomed.info/sct",
        "LOINC": "http://loinc.org",
        "UCUM": "http://unitsofmeasure.org",
    }.get(system)
    if not url_system:
        return None
    url = (
        "https://tx.fhir.org/r4/CodeSystem/$lookup?system="
        + urllib.parse.quote(url_system, safe="")
        + "&code="
        + urllib.parse.quote(code, safe="")
    )
    req = urllib.request.Request(url, headers={"Accept": "application/fhir+json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.load(resp)
    except Exception:
        return None
    for param in payload.get("parameter", []):
        if param.get("name") == "display":
            return (param.get("valueString", ""), "tx.fhir.org")
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="do not contact tx.fhir.org")
    args = ap.parse_args()

    concepts: dict[str, dict] = {}
    failures: list[str] = []
    today = dt.date.today().isoformat()

    for key, (system, code, expected, purpose) in CANDIDATES.items():
        if system == "LOCAL":
            # Local concepts are verified by definition: they assert nothing
            # about an external code system.
            concepts[key] = {
                "system": "LOCAL",
                "code": code,
                "display": expected,
                "verified": True,
                "source": "local",
                "verified_at": today,
                "purpose": purpose,
            }
            continue
        hit = lookup_offline(system, code)
        if hit is None and not args.offline:
            hit = lookup_fhir(system, code)
        if hit is None:
            failures.append(f"{key} ({system}:{code}) could not be verified")
            concepts[key] = {
                "system": system,
                "code": code,
                "display": expected,
                "verified": False,
                "source": None,
                "verified_at": None,
                "purpose": purpose,
            }
            continue
        display, source = hit
        concepts[key] = {
            "system": system,
            "code": code,
            "display": display,
            "verified": True,
            "source": source,
            "verified_at": today,
            "purpose": purpose,
        }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "generated_at": today,
                "note": (
                    "Frozen concept registry. Regenerate with tools/build_concepts.py. "
                    "Never edit codes by hand."
                ),
                "concepts": dict(sorted(concepts.items())),
            },
            indent=2,
        )
        + "\n"
    )

    unverified = [k for k, v in concepts.items() if not v["verified"]]
    print(f"wrote {OUT} ({len(concepts)} concepts, {len(unverified)} unverified)")
    for f in failures:
        print("  FAIL:", f, file=sys.stderr)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
