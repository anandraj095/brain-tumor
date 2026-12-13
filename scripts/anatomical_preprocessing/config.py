"""Static configuration: paths, sequence discovery patterns and DSC settings."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

SCRIPT_PATH = Path(__file__).resolve()
SCRIPTS_DIR = SCRIPT_PATH.parent.parent
PROJECT_ROOT = SCRIPTS_DIR.parent
DEFAULT_BIDS_DIR = PROJECT_ROOT / "bid_dataset"
DEFAULT_DERIV_DIR = PROJECT_ROOT / "output" / "derivatives"


@dataclass(frozen=True)
class SequenceSpec:
    canonical_name: str
    report_label: str
    modality_folder: str
    patterns: Tuple[str, ...]
    interpolation: str = "Linear"
    priority: int = 100
    representative_strategy: str = "auto"


INVENTORY_SEQUENCE_SPECS: Tuple[SequenceSpec, ...] = (
    SequenceSpec(
        canonical_name="T1",
        report_label="T1",
        modality_folder="anat",
        patterns=(
            "anat/*_acq-pre*_T1w.nii.gz",
            "anat/*pre*contrast*T1w.nii.gz",
            "anat/*_T1w.nii.gz",
        ),
        priority=10,
    ),
    SequenceSpec(
        canonical_name="T1C",
        report_label="T1c",
        modality_folder="anat",
        patterns=(
            "anat/*_ce-gadolinium_T1w.nii.gz",
            "anat/*_ce-*_T1w.nii.gz",
            "anat/*post*contrast*T1w.nii.gz",
            "anat/*post*gadolinium*T1w.nii.gz",
        ),
        priority=20,
    ),
    SequenceSpec(
        canonical_name="T2",
        report_label="T2",
        modality_folder="anat",
        patterns=("anat/*_T2w.nii.gz",),
        priority=30,
    ),
    SequenceSpec(
        canonical_name="FLAIR",
        report_label="FLAIR",
        modality_folder="anat",
        patterns=("anat/*_FLAIR.nii.gz",),
        priority=40,
    ),
    SequenceSpec(
        canonical_name="DSC",
        report_label="DSC",
        modality_folder="perf",
        patterns=("perf/*_dsc.nii.gz", "perf/*_dscbold.nii.gz"),
        priority=50,
    ),
    SequenceSpec(
        canonical_name="DCE",
        report_label="DCE",
        modality_folder="perf",
        patterns=("perf/*_dce.nii.gz",),
        priority=60,
    ),
    SequenceSpec(
        canonical_name="ASL",
        report_label="ASL",
        modality_folder="perf",
        patterns=("perf/*_asl.nii.gz",),
        priority=70,
    ),
    SequenceSpec(
        canonical_name="DTI_DWI",
        report_label="DTI/DWI",
        modality_folder="dwi",
        patterns=("dwi/*_acq-dti_dwi.nii.gz", "dwi/*_dwi.nii.gz"),
        priority=80,
        representative_strategy="dwi_b0_or_mean",
    ),
    SequenceSpec(
        canonical_name="SWI_MAG",
        report_label="SWI mag",
        modality_folder="swi",
        patterns=(
            "swi/*part-mag*_swi.nii.gz",
            "swi/*rec-mag*_swi.nii.gz",
            "swi/*desc-mag*_swi.nii.gz",
            "swi/*_swi.nii.gz",
        ),
        priority=90,
    ),
    SequenceSpec(
        canonical_name="SWI_PHASE",
        report_label="SWI phase",
        modality_folder="swi",
        patterns=(
            "swi/*part-phase*_swi.nii.gz",
            "swi/*rec-phase*_swi.nii.gz",
            "swi/*desc-phase*_swi.nii.gz",
            "swi/*phase*_swi.nii.gz",
        ),
        priority=100,
    ),
    SequenceSpec(
        canonical_name="APT",
        report_label="APT",
        modality_folder="anat",
        patterns=("anat/*_apt.nii.gz",),
        priority=110,
    ),
    SequenceSpec(
        canonical_name="POST_GD_FLAIR",
        report_label="Post-Gd FLAIR",
        modality_folder="anat",
        patterns=(
            "anat/*post*gd*FLAIR.nii.gz",
            "anat/*post*gadolinium*FLAIR.nii.gz",
            "anat/*post*contrast*FLAIR.nii.gz",
            "anat/*ce-*_FLAIR.nii.gz",
        ),
        priority=120,
    ),
)

SEQUENCE_BY_NAME = {spec.canonical_name: spec for spec in INVENTORY_SEQUENCE_SPECS}
REFERENCE_SEQUENCE_NAME = "T1C"
PERFUSION_SEQUENCE_NAMES: Tuple[str, ...] = ("DSC", "DCE")
PERFUSION_MOTION_REFERENCE_VOLUME_INDEX = 0
DSC_DEFAULT_BASELINE_VOLS = 8
DSC_OUTPUT_MAP_NAMES: Tuple[str, ...] = ("CBV", "rCBV", "CBF", "rCBF", "MTT", "Tmax", "TTP", "K2")
# Hemisphere containing the tumour: "left", "right" or "auto" (inferred from
# T1c enhancement asymmetry). NAWM normalisation uses the opposite hemisphere.
DEFAULT_TUMOR_SIDE = "auto"

REGISTRATION_SEQUENCE_NAMES: Tuple[str, ...] = (
    "T1",
    "T2",
    "FLAIR",
    "DSC",
    "DCE",
    "ASL",
    "DTI_DWI",
    "SWI_MAG",
    "SWI_PHASE",
    "APT",
    "POST_GD_FLAIR",
)


def get_sequence_spec(canonical_name: str) -> Optional[SequenceSpec]:
    return SEQUENCE_BY_NAME.get(canonical_name)
