"""Unit tests for geometry / NIfTI helpers used by the preprocessing workflow."""
import json

import nibabel as nib
import numpy as np
import pytest

from anatomical_preprocessing.bias_field_correction.n4_bias_field_correction import apply_bias_field
from anatomical_preprocessing.nifti_utils.nifti_ops import (
    bids_derivative_name,
    make_representative_3d_volume,
    save_nifti_like,
)
from anatomical_preprocessing.perfusion.dsc_processing import get_te_milliseconds, get_tr_seconds
from anatomical_preprocessing.perfusion.hemisphere import hemisphere_masks, select_contralateral


def make_affine(flip_x: bool) -> np.ndarray:
    A = np.diag([2.0, 2.0, 2.0, 1.0])
    if flip_x:  # LAS storage: voxel index increases towards the subject's left
        A[0, 0] = -2.0
    return A


def phantom_with_right_tumour(flip_x: bool):
    shape = (40, 40, 20)
    A = make_affine(flip_x)
    brain = np.zeros(shape, bool)
    brain[4:36, 4:36, 2:18] = True
    t1c = np.where(brain, 100.0, 0.0).astype(np.float32)
    x_world = A[0, 0] * np.arange(shape[0]) + A[0, 3]
    midline = np.median(x_world[4:36])
    col = int(np.argmin(np.abs(x_world - (midline + 16))))  # 16 mm to the subject's right
    t1c[col - 3:col + 3, 15:22, 8:12] = 400.0  # enhancing lesion
    return t1c, brain, A


@pytest.mark.parametrize("flip_x", [False, True])
def test_tumour_side_uses_world_coordinates(flip_x):
    t1c, brain, A = phantom_with_right_tumour(flip_x)
    selection, contralateral = select_contralateral(t1c, brain, A, "auto")
    assert selection.tumor_side == "right"
    assert selection.contralateral_side == "left"
    left, _, _ = hemisphere_masks(brain, A)
    assert np.array_equal(contralateral, left)


def test_user_override_of_tumour_side():
    t1c, brain, A = phantom_with_right_tumour(False)
    selection, _ = select_contralateral(t1c, brain, A, "left")
    assert selection.selected_by == "user" and selection.contralateral_side == "right"


def test_bids_derivative_name_inserts_entities_before_suffix(tmp_path):
    name = bids_derivative_name(tmp_path / "sub-001_ses-1_dsc.nii.gz", "desc-motioncorr")
    assert name == "sub-001_ses-1_desc-motioncorr_dsc.nii.gz"


def test_save_nifti_like_keeps_float_precision(tmp_path):
    ref = nib.Nifti1Image(np.zeros((4, 4, 4), np.int16), np.eye(4))
    out = tmp_path / "x.nii.gz"
    save_nifti_like(ref, np.full((4, 4, 4), 0.123, np.float32), out)
    assert np.allclose(nib.load(str(out)).get_fdata(), 0.123, atol=1e-6)


def test_apply_bias_field_uses_one_field_for_all_frames(tmp_path):
    field = np.linspace(0.5, 1.5, 8 * 8 * 8, dtype=np.float32).reshape(8, 8, 8)
    true_signal = np.stack([np.full((8, 8, 8), v, np.float32) for v in (100, 60, 80)], axis=3)
    nib.save(nib.Nifti1Image(true_signal * field[..., None], np.eye(4)), str(tmp_path / "in.nii.gz"))
    nib.save(nib.Nifti1Image(field, np.eye(4)), str(tmp_path / "field.nii.gz"))
    apply_bias_field(tmp_path / "in.nii.gz", tmp_path / "field.nii.gz", tmp_path / "out.nii.gz")
    corrected = nib.load(str(tmp_path / "out.nii.gz")).get_fdata()
    np.testing.assert_allclose(corrected, true_signal, rtol=1e-5)  # temporal contrast preserved


def test_dwi_representative_volume_is_b0(tmp_path):
    data = np.stack([np.full((4, 4, 4), v, np.float32) for v in (900, 300, 310)], axis=3)
    nib.save(nib.Nifti1Image(data, np.eye(4)), str(tmp_path / "dwi.nii.gz"))
    (tmp_path / "dwi.bval").write_text("0 1000 1000\n")
    make_representative_3d_volume(tmp_path / "dwi.nii.gz", tmp_path / "rep.nii.gz", "dwi_b0_or_mean", tmp_path / "dwi.bval")
    assert np.allclose(nib.load(str(tmp_path / "rep.nii.gz")).get_fdata(), 900)


def test_sidecar_timing_units(tmp_path):
    nifti = tmp_path / "dsc.nii.gz"
    nifti.touch()
    (tmp_path / "dsc.json").write_text(json.dumps({"RepetitionTime": 1500, "EchoTime": 0.03}))
    assert get_tr_seconds(nifti) == pytest.approx(1.5)
    assert get_te_milliseconds(nifti) == pytest.approx(30.0)
