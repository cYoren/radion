"""What a measurement *is*, in the terms a task can ask for.

A task does not ask for "a number in mm"; it asks for a quantity — the longest
in-plane diameter, an equivalent diameter, a volume, a mean density. Scoring
compares a number against a number, so if the quantity is not checked first, a
correct caliper reading can be scored against an equivalent diameter and look
like a 3 mm error. That is exactly what the first oracle run found.

Every measurement that can answer a task declares its quantity here, in one
place, next to the definition file that describes it.
"""

from __future__ import annotations

QUANTITY_UNITS: dict[str, str] = {
    "distance": "mm",
    "bidimensional_long": "mm",
    "bidimensional_short": "mm",
    "equivalent_diameter": "mm",
    "volume": "mm3",
    "area": "mm2",
    "mean_density": "HU",
    "ratio": "ratio",
    "angle": "deg",
    "point": "mm",
    "region": "mm3",
    "findings": "",
}

#: Quantity each family is scored on. A family that is not here cannot be scored.
FAMILY_QUANTITY: dict[str, str] = {
    "nodule-diameter": "bidimensional_long",
    "nodule-equivalent-diameter": "equivalent_diameter",
    "nodule-volume": "volume",
    "organ-volume": "volume",
    "organ-density": "mean_density",
    "vessel-diameter": "bidimensional_long",
    "cardiothoracic-ratio": "ratio",
    "lung-area": "area",
    "nodule-locate": "point",
    "organ-locate": "point",
}


def quantity_unit(quantity: str) -> str:
    """The unit a quantity is *measured* in, which is its canonical unit."""
    if quantity not in QUANTITY_UNITS:
        raise KeyError(f"unknown quantity {quantity!r}")
    return QUANTITY_UNITS[quantity]


#: Units that measure the same thing, and the factor to multiply a value by.
#: A pack may ask a volume question in mL while the instrument reports mm3: the
#: quantity is the same and the unit is presentation, not a different measurement.
UNIT_FAMILIES: dict[str, tuple[str, float]] = {
    "mm": ("length", 1.0),
    "cm": ("length", 10.0),
    "mm3": ("volume", 1.0),
    "cm3": ("volume", 1000.0),
    "mL": ("volume", 1000.0),
    "mm2": ("area", 1.0),
    "cm2": ("area", 100.0),
    "HU": ("density", 1.0),
    "ratio": ("ratio", 1.0),
    "deg": ("angle", 1.0),
}


def convert(value: float, from_unit: str, to_unit: str) -> float:
    """Convert between units of the same family, refusing across families."""
    if from_unit == to_unit:
        return value
    source = UNIT_FAMILIES.get(from_unit)
    target = UNIT_FAMILIES.get(to_unit)
    if source is None or target is None or source[0] != target[0]:
        raise KeyError(f"cannot convert {from_unit!r} to {to_unit!r}")
    # Every factor is "how many canonical units in one of these".
    return value * source[1] / target[1]


def same_family(a: str, b: str) -> bool:
    source = UNIT_FAMILIES.get(a)
    target = UNIT_FAMILIES.get(b)
    return bool(source and target and source[0] == target[0])


def measurement_quantity(measurement: dict) -> str:
    """The quantity a measurement payload answers, from its own ``kind``."""
    kind = str(measurement.get("kind") or "")
    if kind == "bidimensional":
        # A mask measurement carries both axes; a task picks one via its answer.
        return "bidimensional_long"
    if kind == "mask":
        return "equivalent_diameter"
    if kind == "roi":
        return "mean_density"
    if kind == "distance":
        return "distance"
    if kind == "area":
        return "area"
    if kind == "ratio":
        return "ratio"
    if kind == "angle":
        return "angle"
    return "unknown"


def measurement_value(measurement: dict, quantity: str) -> float | None:
    """Read the number a measurement reports for a quantity, or None."""
    kind = str(measurement.get("kind") or "")
    if quantity == "bidimensional_long":
        # Only a caliper answers a caliper question. An equivalent diameter is the
        # diameter of the sphere with the same volume, which is systematically
        # smaller than the long axis of an ellipsoid, so accepting a mask here
        # would score a wrong instrument as a small error — the exact confusion
        # this module exists to prevent.
        return float(measurement["long_mm"]) if kind == "bidimensional" else None
    if quantity == "bidimensional_short":
        return float(measurement["short_mm"]) if kind == "bidimensional" else None
    if quantity == "equivalent_diameter":
        return float(measurement["equivalent_diameter_mm"]) if kind == "mask" else None
    if quantity == "volume":
        return float(measurement["volume_mm3"]) if kind == "mask" else None
    if quantity == "mean_density":
        return float(measurement["mean"]) if kind == "roi" else None
    if quantity == "area":
        return float(measurement["area_mm2"]) if kind == "area" else None
    if quantity == "ratio":
        return float(measurement["value"]) if kind == "ratio" else None
    if quantity == "angle":
        return float(measurement["degrees"]) if kind == "angle" else None
    if quantity == "distance":
        return float(measurement["mm"]) if kind == "distance" else None
    return None


#: Quantities that are a length, so a caliper, a mask and a ruler can each report one.
#: The short axis is not here: only a caliper reports it, so nothing can corroborate it.
LENGTH_QUANTITIES = ("bidimensional_long", "equivalent_diameter", "distance")


def length_mm(measurement: dict) -> float | None:
    """The length a measurement reports, whichever instrument made it, or None.

    Used only to ask whether two different instruments agree; whether either is
    the instrument a task is scored on is :func:`measurement_value`'s question.
    """
    kind = str(measurement.get("kind") or "")
    key = {"bidimensional": "long_mm", "mask": "equivalent_diameter_mm", "distance": "mm"}.get(kind)
    return float(measurement[key]) if key and measurement.get(key) is not None else None


def available_quantities(measurement: dict) -> list[str]:
    """Every quantity one measurement can answer. Used to explain a mismatch."""
    return [name for name in QUANTITY_UNITS if measurement_value(measurement, name) is not None]


__all__ = [
    "FAMILY_QUANTITY",
    "LENGTH_QUANTITIES",
    "length_mm",
    "QUANTITY_UNITS",
    "available_quantities",
    "measurement_quantity",
    "measurement_value",
    "quantity_unit",
    "same_family",
    "UNIT_FAMILIES",
    "convert",
]
