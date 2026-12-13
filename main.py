#!/usr/bin/env python3
"""End-to-end brain-tumour MRI pipeline.

    raw DICOM export ─► rename (pseudonymise folders) ─► BIDScoin (DICOM → BIDS)
                     ─► preprocessing + DSC perfusion quantification ─► derivatives/

Examples
--------
Full run on new scanner exports placed in ``source_dataset/``::

    python main.py --device cpu

Run only the image-processing stage on an existing BIDS dataset::

    python main.py --bids-dir examples/synthetic_bids --derivatives-dir examples/synthetic_output \\
        --skip-rename --skip-bidscoiner
"""
from __future__ import annotations

import argparse
from pathlib import Path

from scripts.anatomical_preprocessing.config import DEFAULT_DERIV_DIR, DEFAULT_TUMOR_SIDE
from scripts.anatomical_preprocessing.workflow import run_anatomical_preprocessing
from scripts.bidscoiner import DEFAULT_BIDSMAP, DEFAULT_BIDS_DIR, DEFAULT_SOURCE_DIR, run_bidscoiner, source_dataset_has_data
from scripts.rename import DEFAULT_LOG_FILE, rename_source_dataset


def banner(title: str) -> None:
    print("\n" + "=" * 80 + f"\n{title}\n" + "=" * 80, flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rename source data -> BIDScoin -> preprocessing + DSC perfusion quantification",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR, help="Raw DICOM exports")
    parser.add_argument("--bids-dir", type=Path, default=DEFAULT_BIDS_DIR, help="BIDS dataset root")
    parser.add_argument("--bidsmap", type=Path, default=DEFAULT_BIDSMAP, help="BIDScoin bidsmap.yaml")
    parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG_FILE, help="Private subject-mapping log")
    parser.add_argument("--derivatives-dir", type=Path, default=DEFAULT_DERIV_DIR)
    parser.add_argument("--subject", type=str, default=None, help="e.g. sub-001")
    parser.add_argument("--session", type=str, default=None, help="e.g. ses-1")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu", help="HD-BET device")
    parser.add_argument("--tumor-side", choices=["auto", "left", "right"], default=DEFAULT_TUMOR_SIDE,
                        help="Tumour hemisphere; NAWM reference is taken from the opposite side")
    parser.add_argument("--overwrite", action="store_true", help="Recompute existing outputs")
    parser.add_argument("--force-bidscoiner", action="store_true")
    parser.add_argument("--cleanup-source", action="store_true",
                        help="Delete raw data from --source-dir after a successful BIDScoin conversion")
    parser.add_argument("--skip-rename", action="store_true")
    parser.add_argument("--skip-bidscoiner", action="store_true")
    parser.add_argument("--skip-preprocessing", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_dir = args.source_dir.resolve()
    bids_dir = args.bids_dir.resolve()

    banner("STEP 1: normalise source folder names")
    if args.skip_rename:
        print("Skipped.")
    elif source_dataset_has_data(source_dir):
        rename_source_dataset(source_dir=source_dir, bids_dir=bids_dir, log_file=args.log_file.resolve())
    else:
        print(f"No raw data in {source_dir}; nothing to rename.")

    banner("STEP 2: DICOM -> BIDS (BIDScoin)")
    if args.skip_bidscoiner:
        print("Skipped.")
    elif source_dataset_has_data(source_dir):
        run_bidscoiner(
            source_dir=source_dir,
            bids_dir=bids_dir,
            bidsmap_path=args.bidsmap.resolve(),
            participants=[args.subject] if args.subject else None,
            force=args.force_bidscoiner,
            cleanup_source=args.cleanup_source,
        )
    else:
        print(f"No raw data in {source_dir}; using the existing BIDS dataset.")

    banner("STEP 3: preprocessing + DSC perfusion quantification")
    if args.skip_preprocessing:
        print("Skipped.")
        return 0
    return run_anatomical_preprocessing(
        bids_dir=bids_dir,
        derivatives_dir=args.derivatives_dir.resolve(),
        subject=args.subject,
        session=args.session,
        device=args.device,
        overwrite=args.overwrite,
        tumor_side=args.tumor_side,
    )


if __name__ == "__main__":
    raise SystemExit(main())
