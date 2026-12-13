from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from ..config import INVENTORY_SEQUENCE_SPECS, REFERENCE_SEQUENCE_NAME, SequenceSpec
from ..common.helpers import write_csv, write_json
from ..nifti_utils.nifti_ops import choose_best_existing, is_usable_image


@dataclass(frozen=True)
class SessionInventoryItem:
    sequence: str
    available: bool
    path: Optional[Path]
    details: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "sequence": self.sequence,
            "available": "yes" if self.available else "no",
            "path": str(self.path) if self.path else "",
            "details": self.details,
        }


def _filter_candidates(spec: SequenceSpec, candidates: List[Path]) -> List[Path]:
    filtered: List[Path] = []
    for candidate in candidates:
        name = candidate.name.lower()

        if spec.canonical_name == "T1":
            if any(token in name for token in ("ce-", "post", "gadolinium")):
                continue
        elif spec.canonical_name == "T1C":
            if not any(token in name for token in ("ce-", "post", "gadolinium", "contrast")):
                continue
        elif spec.canonical_name == "SWI_MAG":
            if "phase" in name or "part-phase" in name or "rec-phase" in name:
                continue
        elif spec.canonical_name == "SWI_PHASE":
            if not any(token in name for token in ("phase", "part-phase", "rec-phase", "desc-phase")):
                continue
        elif spec.canonical_name == "POST_GD_FLAIR":
            if not any(token in name for token in ("post", "ce-", "gadolinium", "contrast")):
                continue
        elif spec.canonical_name == "FLAIR":
            if any(token in name for token in ("post", "ce-", "gadolinium", "contrast")):
                continue

        if is_usable_image(candidate):
            filtered.append(candidate)

    return filtered


def find_sequence_file(session_dir: Path, spec: SequenceSpec) -> Optional[Path]:
    candidates: List[Path] = []
    for pattern in spec.patterns:
        candidates.extend(sorted(session_dir.glob(pattern)))

    filtered = _filter_candidates(spec, candidates)
    best = choose_best_existing(filtered)

    if best is None and spec.canonical_name == "SWI_MAG":
        fallback = [path for path in candidates if path.is_file() and is_usable_image(path)]
        return choose_best_existing(fallback)

    return best


def auto_detect_sequences(session_dir: Path) -> Dict[str, SessionInventoryItem]:
    inventory: Dict[str, SessionInventoryItem] = {}

    for spec in INVENTORY_SEQUENCE_SPECS:
        matched = find_sequence_file(session_dir, spec)
        inventory[spec.canonical_name] = SessionInventoryItem(
            sequence=spec.report_label,
            available=matched is not None,
            path=matched,
            details="Detected automatically" if matched else "Not present; branch will be skipped gracefully",
        )

    return inventory


def get_reference_image(session_inventory: Dict[str, SessionInventoryItem]) -> Optional[Path]:
    reference_item = session_inventory.get(REFERENCE_SEQUENCE_NAME)
    return reference_item.path if reference_item and reference_item.available else None


def write_inventory_reports(
    inventory_dir: Path,
    subject: str,
    session: str,
    session_inventory: Dict[str, SessionInventoryItem],
) -> None:
    rows = [item.to_dict() for item in session_inventory.values()]
    csv_path = inventory_dir / f"{subject}_{session}_sequence_inventory.csv"
    json_path = inventory_dir / f"{subject}_{session}_sequence_inventory.json"
    write_csv(csv_path, rows, ["sequence", "available", "path", "details"])
    write_json(
        json_path,
        {
            "subject": subject,
            "session": session,
            "auto_detected_sequences": rows,
        },
    )
