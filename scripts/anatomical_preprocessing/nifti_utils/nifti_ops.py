from __future__ import annotations

import shutil
from pathlib import Path
from typing import Iterable, Optional, Tuple

import nibabel as nib
import numpy as np

from ..common.helpers import PipelineError


def load_nifti_shape(path: Path) -> Tuple[int, ...]:
    img = nib.load(str(path))
    return tuple(int(v) for v in img.shape)


def nifti_ndim(path: Path) -> int:
    return len(load_nifti_shape(path))


def is_usable_image(path: Path) -> bool:
    try:
        shape = load_nifti_shape(path)
    except Exception:
        return False

    if len(shape) < 3:
        return False
    if shape[0] < 8 or shape[1] < 8:
        return False
    if shape[2] <= 1:
        return False
    return True


def choose_best_existing(candidates: Iterable[Path]) -> Optional[Path]:
    valid = [path for path in candidates if path.is_file() and is_usable_image(path)]
    return sorted(valid)[0] if valid else None


def stem_nii_gz(path: Path) -> str:
    return path.name[:-7] if path.name.endswith(".nii.gz") else path.stem


def bids_derivative_name(input_path: Path, *entities: str) -> str:
    stem = stem_nii_gz(input_path)
    parts = stem.split("_")

    if len(parts) <= 1:
        extra = "_".join(entity for entity in entities if entity)
        return f"{stem}_{extra}.nii.gz" if extra else f"{stem}.nii.gz"

    suffix = parts[-1]
    base = parts[:-1]
    derived_parts = [*base, *(entity for entity in entities if entity), suffix]
    return "_".join(derived_parts) + ".nii.gz"


def save_nifti_like(reference_img: nib.Nifti1Image, data: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = reference_img.header.copy()
    # Raw scanner images are usually int16; keep derived data as float32 so
    # nibabel does not silently re-quantise it on save.
    header.set_data_dtype(np.float32)
    header["scl_slope"] = np.nan
    header["scl_inter"] = np.nan
    new_img = nib.Nifti1Image(np.asarray(data, dtype=np.float32), affine=reference_img.affine, header=header)
    nib.save(new_img, str(output_path))


def copy_if_exists(src: Path, dst: Path) -> None:
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def maybe_copy_json_sidecar(src_nifti: Path, dst_nifti: Path) -> None:
    src_json = src_nifti.with_suffix("").with_suffix(".json")
    dst_json = dst_nifti.with_suffix("").with_suffix(".json")
    copy_if_exists(src_json, dst_json)


def maybe_copy_dwi_sidecars(src_nifti: Path, dst_nifti: Path) -> None:
    for ext in (".bval", ".bvec", ".json"):
        src = src_nifti.with_suffix("").with_suffix(ext)
        dst = dst_nifti.with_suffix("").with_suffix(ext)
        copy_if_exists(src, dst)


def make_representative_3d_volume(
    input_path: Path,
    output_path: Path,
    representative_strategy: str = "auto",
    bval_path: Optional[Path] = None,
) -> Path:
    img = nib.load(str(input_path))
    data = img.get_fdata(dtype=np.float32)

    if data.ndim == 3:
        save_nifti_like(img, data.astype(np.float32), output_path)
        return output_path

    if data.ndim != 4:
        raise PipelineError(
            f"Unsupported image dimensionality for representative volume: {input_path} -> {data.shape}"
        )

    representative = None
    use_dwi_strategy = representative_strategy in {"auto", "dwi_b0_or_mean"}

    if use_dwi_strategy and bval_path is not None and bval_path.is_file():
        try:
            bvals = np.loadtxt(str(bval_path), ndmin=1)
            bvals = np.atleast_1d(bvals).astype(float)
            if bvals.size == data.shape[3]:
                b0_indices = np.where(bvals <= 50)[0]
                if b0_indices.size > 0:
                    representative = data[:, :, :, int(b0_indices[0])]
        except Exception:
            representative = None

    if representative is None:
        representative = data.mean(axis=3)

    save_nifti_like(img, np.asarray(representative, dtype=np.float32), output_path)
    return output_path
