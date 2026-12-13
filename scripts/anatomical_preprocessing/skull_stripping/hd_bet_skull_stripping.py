from __future__ import annotations

import subprocess
import time
from functools import lru_cache
from pathlib import Path
from typing import List, Tuple

from ..common.helpers import PipelineError, run_command
from ..nifti_utils.nifti_ops import stem_nii_gz


MASK_SUFFIXES = (
    "_bet.nii.gz",
    "_mask.nii.gz",
    ".nii.gz_mask.nii.gz",
    "_bet_mask.nii.gz",
    "_brain_mask.nii.gz",
)


@lru_cache(maxsize=1)
def _hd_bet_help_text() -> str:
    for help_cmd in (["hd-bet", "-h"], ["hd-bet", "--help"]):
        try:
            result = subprocess.run(
                help_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
        except OSError:
            return ""
        if result.stdout:
            return result.stdout
    return ""


def _supports_any_flag(help_text: str, *flags: str) -> bool:
    return any(flag in help_text for flag in flags)


def expected_hdbet_brain_paths(output_brain_path: Path) -> List[Path]:
    stem = stem_nii_gz(output_brain_path)
    return [
        output_brain_path,
        output_brain_path.parent / f"{stem}_brain.nii.gz",
    ]


def expected_hdbet_mask_paths(output_brain_path: Path) -> List[Path]:
    stem = stem_nii_gz(output_brain_path)
    return [
        output_brain_path.parent / f"{stem}_bet.nii.gz",
        output_brain_path.parent / f"{stem}_mask.nii.gz",
        output_brain_path.parent / f"{stem}.nii.gz_mask.nii.gz",
        output_brain_path.parent / f"{stem}_bet_mask.nii.gz",
        output_brain_path.parent / f"{stem}_brain_mask.nii.gz",
    ]


def build_hd_bet_command(input_path: Path, output_brain_path: Path, device: str) -> List[str]:
    help_text = _hd_bet_help_text()
    cmd = [
        "hd-bet",
        "-i",
        str(input_path),
        "-o",
        str(output_brain_path),
        "-device",
        device,
    ]

    if _supports_any_flag(help_text, " -mode", "\n-mode", "\t-mode"):
        cmd.extend(["-mode", "fast"])

    if device == "cpu":
        if _supports_any_flag(help_text, "--disable_tta"):
            cmd.append("--disable_tta")
        elif _supports_any_flag(help_text, " -tta", "\n-tta", "\t-tta"):
            cmd.extend(["-tta", "0"])

    if _supports_any_flag(help_text, "--save_bet_mask"):
        cmd.append("--save_bet_mask")

    return cmd


def _discover_first_existing(paths: List[Path]) -> Path | None:
    return next((path for path in paths if path.exists()), None)


def _is_mask_like(path: Path) -> bool:
    name = path.name.lower()
    return any(name.endswith(suffix) for suffix in MASK_SUFFIXES) or "mask" in name


def _discover_mask_from_glob(search_root: Path, output_brain_path: Path) -> Path | None:
    stem = stem_nii_gz(output_brain_path)
    discovered = sorted(
        path
        for path in search_root.glob(f"{stem}*.nii.gz")
        if _is_mask_like(path)
    )
    return discovered[0] if discovered else None


def _discover_brain_from_glob(search_root: Path, output_brain_path: Path) -> Path | None:
    stem = stem_nii_gz(output_brain_path)
    discovered = sorted(
        path
        for path in search_root.glob(f"{stem}*.nii.gz")
        if not _is_mask_like(path)
    )
    return discovered[0] if discovered else None


def _find_hd_bet_outputs(output_brain_path: Path) -> Tuple[Path | None, Path | None]:
    produced_brain = _discover_first_existing(expected_hdbet_brain_paths(output_brain_path))
    if produced_brain is None:
        produced_brain = _discover_brain_from_glob(output_brain_path.parent, output_brain_path)

    mask_path = _discover_first_existing(expected_hdbet_mask_paths(output_brain_path))
    if mask_path is None and produced_brain is not None:
        mask_path = _discover_first_existing(expected_hdbet_mask_paths(produced_brain))
    if mask_path is None:
        mask_path = _discover_mask_from_glob(output_brain_path.parent, output_brain_path)

    return produced_brain, mask_path


def run_hd_bet(input_path: Path, output_brain_path: Path, device: str) -> Tuple[Path, Path]:
    output_brain_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = build_hd_bet_command(input_path, output_brain_path, device)
    run_command(cmd)

    produced_brain, mask_path = _find_hd_bet_outputs(output_brain_path)

    if produced_brain is None or mask_path is None:
        deadline = time.time() + 15.0
        while time.time() < deadline:
            time.sleep(0.5)
            produced_brain, mask_path = _find_hd_bet_outputs(output_brain_path)
            if produced_brain is not None and mask_path is not None:
                break

    if produced_brain is None or mask_path is None:
        raise PipelineError(
            "HD-BET finished but expected brain and mask outputs were not found. "
            f"Checked under: {output_brain_path.parent}"
        )

    return produced_brain, mask_path
