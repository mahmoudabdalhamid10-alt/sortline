"""SortLine: contamination auditing for recycling streams."""

from .contamination import (
    MATERIALS,
    BIN_PROFILES,
    contamination_rate,
    item_evidence,
    contamination_report,
)

__all__ = [
    "MATERIALS",
    "BIN_PROFILES",
    "contamination_rate",
    "item_evidence",
    "contamination_report",
]
__version__ = "0.1.0"
