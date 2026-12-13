#!/usr/bin/env python3
"""Run only the image-processing stage (inventory, preprocessing, DSC) on a BIDS dataset."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from anatomical_preprocessing.config import DEFAULT_BIDS_DIR, DEFAULT_DERIV_DIR, DEFAULT_TUMOR_SIDE
from anatomical_preprocessing.common.helpers import log
from anatomical_preprocessing.workflow import run_anatomical_preprocessing


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sequence inventory and anatomical preprocessing pipeline"
    )
    parser.add_argument(
        "--bids-dir",
        type=Path,
        default=DEFAULT_BIDS_DIR,
        help="Path to BIDS dataset root",
    )
    parser.add_argument(
        "--derivatives-dir",
        type=Path,
        default=DEFAULT_DERIV_DIR,
        help="Output derivatives directory",
    )
    parser.add_argument(
        "--subject",
        type=str,
        default=None,
        help="Optional subject to process, e.g. sub-001",
    )
    parser.add_argument(
        "--session",
        type=str,
        default=None,
        help="Optional session to process, e.g. ses-1",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["cpu", "cuda", "mps"],
        default="cpu",
        help="HD-BET device",
    )
    parser.add_argument(
        "--tumor-side",
        choices=["auto", "left", "right"],
        default=DEFAULT_TUMOR_SIDE,
        help="Tumour hemisphere; NAWM reference is taken from the opposite side",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute outputs even if they already exist",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return run_anatomical_preprocessing(
        bids_dir=args.bids_dir,
        derivatives_dir=args.derivatives_dir,
        subject=args.subject,
        session=args.session,
        device=args.device,
        overwrite=args.overwrite,
        tumor_side=args.tumor_side,
    )


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        log(f"FATAL: {exc}")
        sys.exit(1)
