from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np

from ..common.helpers import PipelineError
from ..nifti_utils.nifti_ops import save_nifti_like


@dataclass(frozen=True)
class MotionCorrectionResult:
    output_path: Path
    reference_volume_path: Path
    average_image_path: Path
    log_path: Path
    transform_prefix: Path
    frames: int
    reference_volume_index: int
    reference_strategy: str


def count_timepoints(input_path: Path) -> int:
    img = nib.load(str(input_path))
    if img.ndim != 4:
        raise PipelineError(f"Motion correction requires a 4D image: {input_path} -> {img.shape}")
    return int(img.shape[3])


def extract_reference_volume(
    input_4d_path: Path,
    output_3d_path: Path,
    volume_index: int = 0,
) -> Path:
    img = nib.load(str(input_4d_path))
    data = img.get_fdata(dtype=np.float32)

    if data.ndim != 4:
        raise PipelineError(
            f"Reference-volume extraction requires a 4D image: {input_4d_path} -> {data.shape}"
        )

    if volume_index < 0 or volume_index >= data.shape[3]:
        raise PipelineError(
            f"Reference volume index {volume_index} is out of bounds for {input_4d_path} with {data.shape[3]} frames"
        )

    save_nifti_like(img, np.asarray(data[:, :, :, volume_index], dtype=np.float32), output_3d_path)

    if not output_3d_path.exists():
        raise PipelineError(f"Failed to create reference volume: {output_3d_path}")

    return output_3d_path


def run_ants_motion_correction(
    input_4d_path: Path,
    output_4d_path: Path,
    reference_volume_path: Path,
    work_prefix: Path,
    log_path: Path,
    reference_volume_index: int = 0,
    interpolation: str = "Linear",
) -> MotionCorrectionResult:
    output_4d_path.parent.mkdir(parents=True, exist_ok=True)
    work_prefix.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    frame_count = count_timepoints(input_4d_path)
    average_image_path = Path(f"{work_prefix}AverageImage.nii.gz")

    cmd = [
        "antsMotionCorr",
        "-d",
        "3",
        "-o",
        f"[{work_prefix},{output_4d_path},{average_image_path}]",
        "-m",
        f"MI[{reference_volume_path},{input_4d_path},1,32,Regular,0.25]",
        "-t",
        "Rigid[0.05]",
        "-i",
        "100x50x20",
        "-s",
        "2x1x0vox",
        "-f",
        "4x2x1",
        "-u",
        "1",
        "-e",
        "1",
        "-p",
        interpolation,
        "--use-histogram-matching",
        "1",
        "-v",
        "1",
    ]

    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    command_text = "[CMD] " + " ".join(str(part) for part in cmd)
    log_contents = command_text + "\n\n" + (result.stdout or "")
    log_path.write_text(log_contents, encoding="utf-8")

    if result.returncode != 0:
        raise PipelineError(
            "Command failed with exit code "
            f"{result.returncode}: {' '.join(str(part) for part in cmd)}\n"
            f"See log: {log_path}"
        )

    if not output_4d_path.exists():
        raise PipelineError(f"antsMotionCorr did not produce output: {output_4d_path}")

    if not average_image_path.exists():
        raise PipelineError(f"antsMotionCorr did not produce average image: {average_image_path}")

    return MotionCorrectionResult(
        output_path=output_4d_path,
        reference_volume_path=reference_volume_path,
        average_image_path=average_image_path,
        log_path=log_path,
        transform_prefix=work_prefix,
        frames=frame_count,
        reference_volume_index=reference_volume_index,
        reference_strategy="first_volume_assumed_precontrast",
    )
