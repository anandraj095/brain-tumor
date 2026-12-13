"""N4 bias-field correction for 3D and 4D images.

For 3D volumes N4 is run directly. For 4D series (DSC/DCE/DWI) a *single*
bias field is estimated on the temporal mean and divided out of every frame.
Running N4 independently per frame would re-normalise the intensity of each
time point and corrupt the contrast-agent / diffusion signal that downstream
quantification depends on.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Optional

import nibabel as nib
import numpy as np

from ..common.helpers import PipelineError, log, run_command
from ..nifti_utils.nifti_ops import save_nifti_like

MIN_FIELD_VALUE = 1e-3


def run_n4_single(
    input_path: Path,
    output_path: Path,
    mask_path: Optional[Path] = None,
    bias_field_path: Optional[Path] = None,
) -> Path:
    """Run ``N4BiasFieldCorrection`` on a 3D image, optionally saving the field."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_spec = str(output_path)
    if bias_field_path is not None:
        bias_field_path.parent.mkdir(parents=True, exist_ok=True)
        output_spec = f"[{output_path},{bias_field_path}]"

    cmd = [
        "N4BiasFieldCorrection",
        "-d", "3",
        "-i", str(input_path),
        "-o", output_spec,
        "-s", "2",
        "-c", "[50x50x30x20,1e-6]",
        "-b", "[200]",
    ]
    if mask_path is not None and mask_path.exists():
        cmd.extend(["-x", str(mask_path)])

    run_command(cmd)

    if not output_path.exists():
        raise PipelineError(f"N4 output not found: {output_path}")
    if bias_field_path is not None and not bias_field_path.exists():
        raise PipelineError(f"N4 bias field not found: {bias_field_path}")
    return output_path


def apply_bias_field(input_path: Path, bias_field_path: Path, output_path: Path) -> Path:
    """Divide a 3D or 4D image by a 3D multiplicative bias field."""
    img = nib.load(str(input_path))
    data = img.get_fdata(dtype=np.float32)
    field = nib.load(str(bias_field_path)).get_fdata(dtype=np.float32)
    if field.shape != data.shape[:3]:
        raise PipelineError(f"Bias field shape {field.shape} does not match image {data.shape}")

    field = np.clip(field, MIN_FIELD_VALUE, None)
    corrected = data / (field[..., None] if data.ndim == 4 else field)
    save_nifti_like(img, corrected.astype(np.float32), output_path)
    return output_path


def run_n4_anydim(
    input_path: Path,
    output_path: Path,
    mask_path: Optional[Path] = None,
    bias_field_path: Optional[Path] = None,
) -> Path:
    """Bias-correct a 3D or 4D image. Returns ``output_path``.

    If ``bias_field_path`` is given, the estimated 3D field is kept there so it
    can be re-applied to derived images (e.g. a motion-corrected series).
    """
    img = nib.load(str(input_path))

    if img.ndim == 3:
        return run_n4_single(input_path, output_path, mask_path, bias_field_path)
    if img.ndim != 4:
        raise PipelineError(f"Unsupported dimensionality for N4 correction: {input_path} -> {img.shape}")

    log(f"[N4] 4D input ({img.shape[3]} frames): estimating one bias field on the temporal mean")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="n4_4d_") as tmpdir:
        tmp = Path(tmpdir)
        mean_path = tmp / "temporal_mean.nii.gz"
        mean_n4_path = tmp / "temporal_mean_n4.nii.gz"
        field_path = bias_field_path or (tmp / "bias_field.nii.gz")

        mean_data = np.asarray(img.dataobj, dtype=np.float32).mean(axis=3)
        save_nifti_like(img.slicer[..., 0], mean_data, mean_path)
        run_n4_single(mean_path, mean_n4_path, mask_path, field_path)
        apply_bias_field(input_path, field_path, output_path)

    if not output_path.exists():
        raise PipelineError(f"Failed to write 4D N4 output: {output_path}")
    return output_path
