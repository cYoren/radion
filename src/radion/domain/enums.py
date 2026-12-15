"""Vocabulary shared across the platform.

Terms here are deliberately small and closed. Anything that is *not* closed
(coded clinical concepts) lives in :mod:`radion.domain.codes` and carries an
explicit coding-system identifier, never a bare string.
"""

from __future__ import annotations

from enum import StrEnum


class Modality(StrEnum):
    CT = "CT"
    MR = "MR"
    CR = "CR"
    DX = "DX"
    MG = "MG"
    US = "US"
    PT = "PT"
    NM = "NM"
    XA = "XA"
    OT = "OT"
    SEG = "SEG"
    SR = "SR"
    PR = "PR"
    KO = "KO"


class BodyRegion(StrEnum):
    CHEST = "chest"
    HEAD = "head"
    NECK = "neck"
    ABDOMEN = "abdomen"
    PELVIS = "pelvis"
    SPINE = "spine"
    BREAST = "breast"
    CARDIAC = "cardiac"
    MSK = "msk"
    WHOLE_BODY = "whole_body"
    UNKNOWN = "unknown"


class TaskKind(StrEnum):
    """What a tool does, independent of how it does it."""

    SEGMENTATION = "segmentation"
    DETECTION = "detection"
    CLASSIFICATION = "classification"
    MEASUREMENT = "measurement"
    REGISTRATION = "registration"
    RECONSTRUCTION = "reconstruction"
    IMAGE_TEXT = "image_text"


class Derivation(StrEnum):
    """How an assertion came to exist.

    This is the single most important distinction in the evidence model:
    a *measured* quantity (voxel counts, distances) is a fact about the image,
    while a *predicted* assertion is a hypothesis that needs corroboration.
    Grading treats them differently instead of pretending all numbers are equal.
    """

    MEASURED = "measured"      # deterministic computation over pixels
    PREDICTED = "predicted"    # model output (learned or heuristic detector)
    RULE_BASED = "rule_based"  # threshold applied to measurements (e.g. severity bucket)
    IMPORTED = "imported"      # from metadata or an external report


class ObservationKind(StrEnum):
    """The *shape* of an assertion. A tool may emit several kinds."""

    FINDING = "finding"          # presence/absence of a pathological or anatomical entity
    MEASUREMENT = "measurement"  # a quantity attached to an entity (may stand alone)
    SEGMENTATION = "segmentation"  # a labelled region/mask
    CLASSIFICATION = "classification"  # study- or series-level label/category
    ANATOMY = "anatomy"          # normal anatomy present with properties
    QUALITY = "quality"          # technical adequacy / acquisition properties
    TEXT = "text"                # free text produced by a model (never the only evidence)


class ConfidenceKind(StrEnum):
    """Never pretend that an unnormalised score is a probability."""

    PROBABILITY = "probability"      # calibrated or explicitly probabilistic
    SCORE = "score"                  # arbitrary real number
    LOGIT = "logit"
    HEURISTIC = "heuristic"          # deterministic rule; not evidence of prevalence
    RANK = "rank"
    NOT_APPLICABLE = "n/a"


class Laterality(StrEnum):
    LEFT = "left"
    RIGHT = "right"
    BILATERAL = "bilateral"
    MIDLINE = "midline"
    UNSPECIFIED = "unspecified"
    NOT_APPLICABLE = "n/a"


class Severity(StrEnum):
    NONE = "none"
    MINIMAL = "minimal"
    MILD = "mild"
    MODERATE = "moderate"
    SEVERE = "severe"
    UNKNOWN = "unknown"


class Presence(StrEnum):
    PRESENT = "present"
    ABSENT = "absent"
    INDETERMINATE = "indeterminate"


class Support(StrEnum):
    """Result of asking a tool whether it wants a study."""

    YES = "yes"
    MAYBE = "maybe"
    NO = "no"


class EvidenceGrade(StrEnum):
    """How well a finding is substantiated. Drives report language and UI."""

    A = "A"  # >=2 independent tools agree, pixel-level geometry, calibrated confidence
    B = "B"  # 1 quantitative tool with pixel-level geometry and full provenance
    C = "C"  # 1 tool, study/series level only (no localisation)
    D = "D"  # heuristic/rule-based, incomplete provenance, or unverifiable


class FindingStatus(StrEnum):
    SUPPORTED = "supported"
    UNCERTAIN = "uncertain"
    CONFLICTING = "conflicting"
    SINGLE_SOURCE = "single_source"


class ConflictKind(StrEnum):
    PRESENCE = "presence"            # one tool says present, another absent
    MEASUREMENT = "measurement"      # sizes disagree beyond tolerance
    LOCATION = "location"            # same finding placed far apart
    SEVERITY = "severity"            # grading disagrees
    CLASSIFICATION = "classification"  # mutually exclusive labels disagree


class UncertaintyKind(StrEnum):
    SD = "sd"
    CI95 = "ci95"
    RANGE = "range"
    IQR = "iqr"
    UNKNOWN = "unknown"


class RunStatus(StrEnum):
    PENDING = "pending"
    SELECTED = "selected"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"       # router chose not to run it
    TIMEOUT = "timeout"
    ABSTAINED = "abstained"   # ran, but declined to assert


class ReviewState(StrEnum):
    """Human review state of a preliminary report."""

    UNREVIEWED = "unreviewed"
    IN_REVIEW = "in_review"
    AGREED = "agreed"
    AMENDED = "amended"
    REJECTED = "rejected"
