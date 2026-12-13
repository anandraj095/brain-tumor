#!/usr/bin/env python3
"""Normalise raw DICOM export folders into a BIDScoin-friendly layout.

Scanner exports arrive as ``<anything>_sub-XXX_<anything>/<StudyDate>/<Series>/``.
This step renames them in place to ``sub-XXX/ses-N/<Series>/`` where ``N`` continues
the session numbering already present in the BIDS dataset.

The original folder names usually contain patient identifiers, so the
original -> pseudonymised mapping is written to ``logs/subject_mapping.tsv``,
which is git-ignored and must never be committed.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import List, Optional, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE_DIR = PROJECT_ROOT / "source_dataset"
DEFAULT_BIDS_DIR = PROJECT_ROOT / "bid_dataset"
DEFAULT_LOG_FILE = PROJECT_ROOT / "logs" / "subject_mapping.tsv"

SUBJECT_PATTERN = re.compile(r"sub-\d{3}")
SESSION_PATTERN = re.compile(r"ses-(\d+)")


def extract_subject(folder_name: str) -> Optional[str]:
    match = re.search(r"(sub-\d{3})", folder_name)
    return match.group(1) if match else None


def get_next_session_number(subject_name: str, bids_dir: Path, source_dir: Path) -> int:
    existing_sessions: List[int] = []

    for subject_path in (bids_dir / subject_name, source_dir / subject_name):
        if not subject_path.exists():
            continue

        for item in subject_path.iterdir():
            if not item.is_dir():
                continue
            match = SESSION_PATTERN.fullmatch(item.name)
            if match:
                existing_sessions.append(int(match.group(1)))

    return (max(existing_sessions) + 1) if existing_sessions else 1


def ensure_unique_path(path: Path) -> Path:
    if not path.exists():
        return path

    counter = 1
    while True:
        candidate = path.with_name(f"{path.name}__renamed_{counter}")
        if not candidate.exists():
            return candidate
        counter += 1


def rename_source_dataset(
    source_dir: Path = DEFAULT_SOURCE_DIR,
    bids_dir: Path = DEFAULT_BIDS_DIR,
    log_file: Path = DEFAULT_LOG_FILE,
) -> List[Tuple[str, str]]:
    source_dir = source_dir.resolve()
    bids_dir = bids_dir.resolve()
    log_file = log_file.resolve()

    source_dir.mkdir(parents=True, exist_ok=True)
    bids_dir.mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    if not log_file.exists():
        log_file.write_text("subject\tsession\toriginal_name\n", encoding="utf-8")

    print(f"Processing source directory : {source_dir}")
    print(f"Checking BIDS dataset      : {bids_dir}")

    processed: List[Tuple[str, str]] = []

    for dir_path in sorted(source_dir.iterdir()):
        if not dir_path.is_dir():
            continue

        original_folder_name = dir_path.name
        subject_name = (
            original_folder_name
            if SUBJECT_PATTERN.fullmatch(original_folder_name)
            else extract_subject(original_folder_name)
        )

        if subject_name is None:
            print(f"\nSkipping folder: could not extract subject from '{original_folder_name}'")
            continue

        next_session = get_next_session_number(subject_name, bids_dir, source_dir)
        print(f"\nDetected subject: {subject_name}")
        print(f"  Next BIDS session number : ses-{next_session}")

        incoming_sessions = sorted([child for child in dir_path.iterdir() if child.is_dir()])
        for incoming_session in incoming_sessions:
            old_session_name = incoming_session.name
            if SESSION_PATTERN.fullmatch(old_session_name):
                print(f"  Session already normalized: {old_session_name}")
                continue

            new_session_name = f"ses-{next_session}"
            new_session_path = dir_path / new_session_name
            new_session_path = ensure_unique_path(new_session_path)
            incoming_session.rename(new_session_path)

            print(f"  Renamed session: '{old_session_name}' -> '{new_session_path.name}'")
            with log_file.open("a", encoding="utf-8") as log:
                log.write(f"{subject_name}\t{new_session_path.name}\t{old_session_name}\n")
            next_session += 1

        if dir_path.name != subject_name:
            new_subject_path = source_dir / subject_name
            if new_subject_path.exists():
                for child in sorted(dir_path.iterdir()):
                    target_child = ensure_unique_path(new_subject_path / child.name)
                    child.rename(target_child)
                dir_path.rmdir()
                print(
                    f"  Merged subject folder '{dir_path.name}' into existing '{subject_name}'"
                )
            else:
                dir_path.rename(new_subject_path)
                print(f"  Renamed subject folder: '{dir_path.name}' -> '{subject_name}'")
            with log_file.open("a", encoding="utf-8") as log:
                log.write(f"{subject_name}\t\t{original_folder_name}\n")
            processed.append((original_folder_name, subject_name))
        else:
            processed.append((original_folder_name, original_folder_name))

    print("\nRenaming complete.")
    print(f"Log saved to: {log_file}")
    return processed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Normalize source_dataset folder names before BIDScoin conversion")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--bids-dir", type=Path, default=DEFAULT_BIDS_DIR)
    parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG_FILE)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rename_source_dataset(
        source_dir=args.source_dir,
        bids_dir=args.bids_dir,
        log_file=args.log_file,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
