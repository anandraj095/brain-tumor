from __future__ import annotations

import json
from pathlib import Path
from dataclasses import asdict
from typing import Dict, Iterable, Optional

import nibabel as nib
import numpy as np

from ..common.helpers import PipelineError, log, run_command
from ..config import DSC_OUTPUT_MAP_NAMES
from ..nifti_utils.nifti_ops import save_nifti_like
from .hemisphere import select_contralateral


def read_float_from_sidecar(nifti_path: Path, candidate_keys: Iterable[str]) -> float | None:
    json_path = nifti_path.with_suffix("").with_suffix(".json")
    if not json_path.exists():
        return None

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    for key in candidate_keys:
        value = payload.get(key)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def get_tr_seconds(nifti_path: Path, default_value: float = 1.5) -> float:
    value = read_float_from_sidecar(nifti_path, ("RepetitionTime", "TR", "tr"))
    if value is None:
        return float(default_value)
    if value > 20.0:
        return float(value) / 1000.0
    return float(value)


def get_te_milliseconds(nifti_path: Path, default_value: float = 30.0) -> float:
    value = read_float_from_sidecar(nifti_path, ("EchoTime", "TE", "te"))
    if value is None:
        return float(default_value)
    if value < 1.0:
        return float(value) * 1000.0
    return float(value)


def _flirt_apply(in_path: Path, ref_path: Path, mat: Path, out_path: Path, interp: str) -> None:
    run_command([
        "flirt", "-in", str(in_path), "-ref", str(ref_path),
        "-applyxfm", "-init", str(mat), "-out", str(out_path), "-interp", interp,
    ])


def build_dsc_support_files(
    dsc_mc_path: Path,
    t1c_brain_path: Path,
    t1c_brain_mask_path: Path,
    support_dir: Path,
    t1c_head_path: Optional[Path] = None,
    tumor_side: str = "auto",
) -> Dict[str, Path]:
    """Create everything ``dsc_quantify.py`` needs in native DSC space.

    1. Temporal-mean DSC and a rigid (6 dof, normalised MI) DSC<->T1c transform.
       Registration targets the whole-head T1c when available because the
       mean DSC still contains skull/scalp signal.
    2. T1c brain mask propagated into DSC space.
    3. FAST tissue segmentation on T1c -> GM/WM masks (PVE >= 0.9).
    4. NAWM = eroded WM in the hemisphere contralateral to the tumour.
    """
    support_dir.mkdir(parents=True, exist_ok=True)
    fast_prefix = support_dir / "t1c_seg"

    paths = {
        "mean_dsc": support_dir / "meanDSC.nii.gz",
        "dsc2t1c_mat": support_dir / "dsc2t1c.mat",
        "t1c2dsc_mat": support_dir / "t1c2dsc.mat",
        "brain_mask_in_dsc": support_dir / "brain_mask_in_DSC.nii.gz",
        "contralateral_mask": support_dir / "contralateral_hemisphere_mask.nii.gz",
        "hemisphere_json": support_dir / "hemisphere_selection.json",
        "wm_t1c": support_dir / "WM_T1c.nii.gz",
        "gm_t1c": support_dir / "GM_T1c.nii.gz",
        "nawm_t1c": support_dir / "NAWM_T1c.nii.gz",
        "nawm_in_dsc": support_dir / "NAWM_in_DSC.nii.gz",
        "gm_in_dsc": support_dir / "GM_in_DSC.nii.gz",
        "wm_in_dsc": support_dir / "WM_in_DSC.nii.gz",
        "mean_dsc_in_t1c": support_dir / "meanDSC_in_T1c.nii.gz",
        "fast_pve_gm": support_dir / "t1c_seg_pve_1.nii.gz",
        "fast_pve_wm": support_dir / "t1c_seg_pve_2.nii.gz",
    }

    run_command(["fslmaths", str(dsc_mc_path), "-Tmean", str(paths["mean_dsc"])])

    registration_target = t1c_head_path if t1c_head_path and t1c_head_path.exists() else t1c_brain_path
    run_command([
        "flirt", "-in", str(paths["mean_dsc"]), "-ref", str(registration_target),
        "-omat", str(paths["dsc2t1c_mat"]), "-dof", "6", "-cost", "normmi",
    ])
    run_command(["convert_xfm", "-inverse", str(paths["dsc2t1c_mat"]), "-omat", str(paths["t1c2dsc_mat"])])
    _flirt_apply(t1c_brain_mask_path, paths["mean_dsc"], paths["t1c2dsc_mat"], paths["brain_mask_in_dsc"], "nearestneighbour")

    run_command(["fast", "-t", "1", "-n", "3", "-o", str(fast_prefix), str(t1c_brain_path)])
    run_command(["fslmaths", str(paths["fast_pve_wm"]), "-thr", "0.9", "-bin", str(paths["wm_t1c"])])
    run_command(["fslmaths", str(paths["fast_pve_gm"]), "-thr", "0.9", "-bin", str(paths["gm_t1c"])])

    t1c_img = nib.load(str(t1c_brain_path))
    brain = nib.load(str(t1c_brain_mask_path)).get_fdata(dtype=np.float32) > 0.5
    selection, contralateral = select_contralateral(
        t1c_img.get_fdata(dtype=np.float32), brain, t1c_img.affine, tumor_side
    )
    for warning in selection.warnings:
        log(f"[WARN] {warning}")
    log(
        f"[DSC] Tumour side: {selection.tumor_side or 'undetermined'} ({selection.selected_by}); "
        f"NAWM reference hemisphere: {selection.contralateral_side}"
    )
    save_nifti_like(t1c_img, contralateral.astype(np.float32), paths["contralateral_mask"])
    paths["hemisphere_json"].write_text(json.dumps(asdict(selection), indent=2), encoding="utf-8")

    run_command([
        "fslmaths", str(paths["wm_t1c"]), "-mul", str(paths["contralateral_mask"]),
        "-ero", str(paths["nawm_t1c"]),
    ])

    for source_key, target_key in (("nawm_t1c", "nawm_in_dsc"), ("gm_t1c", "gm_in_dsc"), ("wm_t1c", "wm_in_dsc")):
        _flirt_apply(paths[source_key], paths["mean_dsc"], paths["t1c2dsc_mat"], paths[target_key], "nearestneighbour")

    _flirt_apply(paths["mean_dsc"], t1c_brain_path, paths["dsc2t1c_mat"], paths["mean_dsc_in_t1c"], "trilinear")
    return paths


def resample_dsc_maps_to_t1c(
    native_maps_dir: Path,
    t1c_brain_path: Path,
    dsc2t1c_mat: Path,
    output_dir: Path,
    output_prefix: str,
) -> Dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: Dict[str, Path] = {}

    for map_name in DSC_OUTPUT_MAP_NAMES:
        in_map = native_maps_dir / f"{map_name}.nii.gz"
        if not in_map.exists():
            raise PipelineError(f"Missing native DSC map: {in_map}")
        out_map = output_dir / f"{output_prefix}{map_name}.nii.gz"
        _flirt_apply(in_map, t1c_brain_path, dsc2t1c_mat, out_map, "trilinear")
        outputs[map_name] = out_map

    return outputs
