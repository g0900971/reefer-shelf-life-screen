"""Source tags for the v2 calibration.

Each tag points at a line of the two sourcing notes in ``sourcing_notes/``, which give the primary reference for every value. ``ASSUMED`` marks a
modelling choice that no sheet line supports.
"""

from __future__ import annotations

NET = "sourcing_notes/network_sheet.md"
PROD = "sourcing_notes/product_sheet.md"

ASSUMED = "ASSUMED"


def net(line: int | str, note: str = "") -> str:
    """Tag a value read from the network sheet."""
    return f"{NET}:L{line}" + (f" ({note})" if note else "")


def prod(line: int | str, note: str = "") -> str:
    """Tag a value read from the product sheet."""
    return f"{PROD}:L{line}" + (f" ({note})" if note else "")


def assumed(note: str) -> str:
    """Tag a modelling assumption."""
    return f"{ASSUMED}: {note}"


UNVERIFIED = "UNVERIFIED"
DERIVED_MARKS = ("[D]", "derived")


def is_assumed(tag: str) -> bool:
    """True unless the value is read directly from a verified source.

    A row counts as assumed if its source tag contains ASSUMED or UNVERIFIED anywhere,
    or marks the value as derived ([D] / "derived") rather than read.
    """
    t = str(tag)
    return ASSUMED in t or UNVERIFIED in t or any(m in t for m in DERIVED_MARKS)
