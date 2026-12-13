#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Optional


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE_DIR = PROJECT_ROOT / "source_dataset"
DEFAULT_BIDS_DIR = PROJECT_ROOT / "bid_dataset"
DEFAULT_BIDSMAP = DEFAULT_BIDS_DIR / "code" / "bidscoin" / "bidsmap.yaml"


def list_source_entries(source_dir: Path) -> List[Path]:
    if not source_dir.exists():
        return []
    return sorted(path for path in source_dir.iterdir() if path.name not in {".DS_Store"})


def source_dataset_has_data(source_dir: Path = DEFAULT_SOURCE_DIR) -> bool:
    return any(list_source_entries(source_dir))


def build_bidscoiner_command(
    source_dir: Path,
    bids_dir: Path,
    bidsmap_path: Path,
    participants: Optional[Iterable[str]] = None,
    force: bool = False,
) -> List[str]:
    executable = shutil.which("bidscoiner")
    if executable:
        cmd: List[str] = [executable]
    else:
        cmd = [sys.executable, "-m", "bidscoin.bidscoiner"]

    cmd.extend([str(source_dir), str(bids_dir), "-b", str(bidsmap_path)])

    participant_list = [p for p in (participants or []) if p]
    if participant_list:
        cmd.extend(["-p", *participant_list])
    if force:
        cmd.append("-f")
    return cmd


def clear_source_dataset(source_dir: Path) -> None:
    source_dir = source_dir.resolve()
    if source_dir == source_dir.anchor:
        raise ValueError("Refusing to clear filesystem root")

    for path in list_source_entries(source_dir):
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()


def run_bidscoiner(
    source_dir: Path = DEFAULT_SOURCE_DIR,
    bids_dir: Path = DEFAULT_BIDS_DIR,
    bidsmap_path: Path = DEFAULT_BIDSMAP,
    participants: Optional[Iterable[str]] = None,
    force: bool = False,
    cleanup_source: bool = False,
) -> int:
    source_dir = source_dir.resolve()
    bids_dir = bids_dir.resolve()
    bidsmap_path = bidsmap_path.resolve()

    source_dir.mkdir(parents=True, exist_ok=True)
    bids_dir.mkdir(parents=True, exist_ok=True)

    if not bidsmap_path.exists():
        raise FileNotFoundError(f"bidsmap.yaml not found: {bidsmap_path}")

    if not source_dataset_has_data(source_dir):
        print(f"No data found in source_dataset: {source_dir}")
        print("Skipping BIDS coinning.")
        return 0

    cmd = build_bidscoiner_command(
        source_dir=source_dir,
        bids_dir=bids_dir,
        bidsmap_path=bidsmap_path,
        participants=participants,
        force=force,
    )

    print("Running BIDScoiner using the existing bidsmap.yaml...")
    completed = subprocess.run(cmd, cwd=str(PROJECT_ROOT))

    if completed.returncode != 0:
        raise RuntimeError(f"BIDScoiner failed with exit code {completed.returncode}")

    if cleanup_source:
        clear_source_dataset(source_dir)
        print(f"Source dataset cleared: {source_dir}")

    return int(completed.returncode)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run BIDScoiner only, using an existing bidsmap.yaml")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--bids-dir", type=Path, default=DEFAULT_BIDS_DIR)
    parser.add_argument("--bidsmap", type=Path, default=DEFAULT_BIDSMAP)
    parser.add_argument("--participant", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--cleanup-source", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return run_bidscoiner(
        source_dir=args.source_dir,
        bids_dir=args.bids_dir,
        bidsmap_path=args.bidsmap,
        participants=args.participant,
        force=args.force,
        cleanup_source=args.cleanup_source,
    )


if __name__ == "__main__":
    raise SystemExit(main())
