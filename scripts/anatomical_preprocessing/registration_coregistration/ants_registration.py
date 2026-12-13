"""Rigid + affine ANTs registration of a moving image onto the T1c reference."""
from __future__ import annotations

import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Tuple

import nibabel as nib
import numpy as np

from ..common.helpers import PipelineError, log, run_command
from ..nifti_utils.nifti_ops import nifti_ndim

# ANTs reads this at start-up. Respect a user-provided value, otherwise use all cores.
os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", str(os.cpu_count() or 1))


def run_registration(reference_path: Path, moving_rep_path: Path, work_prefix: Path) -> Tuple[Path, Path]:
    """Register a 3D representative moving volume to the reference.

    Two-stage Rigid -> Affine, Mattes mutual information (multi-modal safe),
    4-level multi-resolution pyramid. Returns (affine .mat, warped image).
    """
    work_prefix.parent.mkdir(parents=True, exist_ok=True)
    warped = Path(f"{work_prefix}Warped.nii.gz")
    metric = f"MI[{reference_path},{moving_rep_path},1,32,Regular,0.25]"
    pyramid = [
        "--convergence", "[1000x500x250x0,1e-6,10]",
        "--shrink-factors", "8x4x2x1",
        "--smoothing-sigmas", "3x2x1x0vox",
    ]

    cmd = [
        "antsRegistration",
        "--dimensionality", "3",
        "--float", "0",
        "--output", f"[{work_prefix},{warped}]",
        "--interpolation", "Linear",
        "--winsorize-image-intensities", "[0.005,0.995]",
        "--use-histogram-matching", "0",
        "--initial-moving-transform", f"[{reference_path},{moving_rep_path},1]",
        "--transform", "Rigid[0.1]", "--metric", metric, *pyramid,
        "--transform", "Affine[0.1]", "--metric", metric, *pyramid,
    ]
    run_command(cmd)

    affine_mat = Path(f"{work_prefix}0GenericAffine.mat")
    if not affine_mat.exists():
        raise PipelineError(f"Missing ANTs affine transform: {affine_mat}")
    if not warped.exists():
        raise PipelineError(f"Missing ANTs warped image: {warped}")
    return affine_mat, warped


def _apply_3d(
    moving: Path,
    reference: Path,
    affine_mat: Path,
    output: Path,
    interpolation: str,
    single_thread: bool = False,
) -> Path:
    run_command(
        [
            "antsApplyTransforms",
            "-d", "3",
            "-i", str(moving),
            "-r", str(reference),
            "-o", str(output),
            "-n", interpolation,
            "-t", str(affine_mat),
        ],
        quiet=single_thread,
        env={"ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS": "1"} if single_thread else None,
    )
    if not output.exists():
        raise PipelineError(f"antsApplyTransforms did not produce output: {output}")
    return output


def apply_transform_to_image(
    moving_path: Path,
    reference_path: Path,
    affine_mat: Path,
    output_path: Path,
    interpolation: str,
) -> Path:
    """Apply an affine transform to a 3D or 4D image on the reference grid.

    4D series are split and resampled frame by frame in parallel
    (``antsApplyTransforms -e 3`` is unreliable on large series), then
    re-assembled with the original repetition time preserved.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ndim = nifti_ndim(moving_path)

    if ndim == 3:
        return _apply_3d(moving_path, reference_path, affine_mat, output_path, interpolation)
    if ndim != 4:
        raise PipelineError(f"Unsupported image dimensionality: {ndim}")

    img = nib.load(str(moving_path))
    ref_img = nib.load(str(reference_path))
    n_frames = int(img.shape[3])
    log(f"[INFO] Frame-wise 4D transform ({n_frames} frames): {moving_path.name}")

    transformed = np.zeros((*ref_img.shape[:3], n_frames), dtype=np.float32)
    with tempfile.TemporaryDirectory(prefix="ants_4d_") as tmpdir:
        tmp = Path(tmpdir)

        def warp_frame(t: int) -> None:
            frame_path = tmp / f"frame_{t:04d}.nii.gz"
            warped_path = tmp / f"warped_{t:04d}.nii.gz"
            frame = np.asarray(img.dataobj[..., t], dtype=np.float32)
            nib.save(nib.Nifti1Image(frame, img.affine), str(frame_path))
            _apply_3d(frame_path, reference_path, affine_mat, warped_path, interpolation, single_thread=True)
            transformed[..., t] = nib.load(str(warped_path)).get_fdata(dtype=np.float32)

        workers = max(1, min(8, os.cpu_count() or 1))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(warp_frame, range(n_frames)))

    header = ref_img.header.copy()
    header.set_data_dtype(np.float32)
    out_img = nib.Nifti1Image(transformed, ref_img.affine, header)
    out_img.header.set_xyzt_units(*img.header.get_xyzt_units())
    zooms = tuple(ref_img.header.get_zooms()[:3]) + (float(img.header.get_zooms()[3]),)
    out_img.header.set_zooms(zooms)
    nib.save(out_img, str(output_path))

    if not output_path.exists():
        raise PipelineError(f"Failed to create output: {output_path}")
    return output_path
