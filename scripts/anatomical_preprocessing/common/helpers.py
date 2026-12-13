from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence


class PipelineError(RuntimeError):
    pass


class DependencyError(PipelineError):
    pass


REQUIRED_EXTERNAL_TOOLS = (
    "hd-bet",
    "antsRegistration",
    "antsApplyTransforms",
    "antsMotionCorr",
    "N4BiasFieldCorrection",
    "mcflirt",
    "fslmaths",
    "flirt",
    "convert_xfm",
    "fast",
)


def log(message: str) -> None:
    print(message, flush=True)


def run_command(
    cmd: Sequence[str],
    *,
    env: Optional[Dict[str, str]] = None,
    quiet: bool = False,
) -> str:
    """Run an external tool, echoing the command; raise ``PipelineError`` on failure.

    ``env`` entries are added on top of the current environment. With
    ``quiet=True`` output is only printed if the command fails.
    """
    if not quiet:
        log("[CMD] " + " ".join(str(part) for part in cmd))
    result = subprocess.run(
        [str(part) for part in cmd],
        env={**os.environ, **env} if env else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if result.stdout and (not quiet or result.returncode != 0):
        print(result.stdout, flush=True)
    if result.returncode != 0:
        raise PipelineError(
            f"Command failed with exit code {result.returncode}: {' '.join(str(part) for part in cmd)}"
        )
    return result.stdout or ""


def configure_fsl_environment() -> None:
    """FSL tools (e.g. ``fast``) crash without FSLDIR. For conda installs FSLDIR is the env prefix."""
    if not os.environ.get("FSLDIR"):
        prefix = os.environ.get("CONDA_PREFIX")
        if prefix and (Path(prefix) / "bin" / "flirt").exists():
            os.environ["FSLDIR"] = prefix
    os.environ.setdefault("FSLOUTPUTTYPE", "NIFTI_GZ")


def ensure_dependencies() -> None:
    configure_fsl_environment()
    missing = [tool for tool in REQUIRED_EXTERNAL_TOOLS if shutil.which(tool) is None]
    if missing:
        raise DependencyError(
            "Missing required external tools: "
            + ", ".join(missing)
            + "\nInstall ANTs, FSL, HD-BET, and the Python dependencies inside the conda environment, then rerun."
        )


def list_subject_dirs(bids_dir: Path, requested_subject: Optional[str]) -> List[Path]:
    if requested_subject:
        candidate = bids_dir / requested_subject
        return [candidate] if candidate.is_dir() else []
    return sorted(path for path in bids_dir.glob("sub-*") if path.is_dir())


def list_session_dirs(subject_dir: Path, requested_session: Optional[str]) -> List[Path]:
    if requested_session:
        candidate = subject_dir / requested_session
        return [candidate] if candidate.is_dir() else []

    sessions = sorted(path for path in subject_dir.glob("ses-*") if path.is_dir())
    return sessions if sessions else [subject_dir]


def relative_session_id(session_dir: Path, subject_dir: Path) -> str:
    return session_dir.name if session_dir != subject_dir else "nosession"


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def read_json(path: Path) -> object:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def write_csv(path: Path, rows: List[Dict[str, str]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
