#!/usr/bin/env python3
"""Build a synthetic brain-tumour MRI session with known ground truth.

Patient data cannot be shared, so the pipeline is validated end to end on a
digital phantom built from the MNI152 head template (shipped with FSL):

* T1c (1 mm, with skull) - enhancing tumour rim, necrotic core, smooth bias field
* T1w, FLAIR             - separate head poses (tests ANTs registration)
* DSC (2x2x4 mm, 60 frames, TR 1.5 s, TE 30 ms)
    - oblique LAS-stored grid and a different head pose (tests DSC->T1c registration
      and world-space hemisphere handling)
    - indicator-dilution tissue curves C(t) = CBF·(Ca ⊗ e^(-t/MTT)) per tissue class
    - arteries for automatic AIF selection, Boxerman-type T1 leakage in the rim
    - abrupt head motion from frame 35 on, Gaussian noise (SNR 80)
* DCE (16 frames) and DWI (b0 + 6 directions) - exercise the generic branches

Ground truth (class fractions, rCBV/rCBF/MTT/K2 maps on the DSC grid, the true
DSC pose and tumour masks) is written next to the BIDS dataset for
``validate_synthetic.py``.

Usage::

    python validation/make_synthetic_subject.py --out-bids examples/synthetic_bids \\
        --out-truth examples/synthetic_ground_truth
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

RNG_SEED = 20240614
SUBJECT, SESSION = "sub-001", "ses-1"

# Tissue physiology. CBV in ml/100 g, CBF in ml/100 g/min, MTT = CBV/CBF (s).
TISSUE = {
    #            CBV    CBF   S0 (DSC)
    "gm":     (4.0,  60.0, 1.00),
    "wm":     (2.0,  22.0, 0.85),
    "csf":    (0.0,   0.0, 1.40),
    "edema":  (1.6,  16.0, 1.15),
    "rim":    (8.0, 100.0, 1.05),
    "core":   (0.5,   5.0, 1.30),
    "artery": (100.0, None, 0.90),  # pure blood: residue is instantaneous
    "scalp":  (0.0,   0.0, 0.35),
}
KAPPA_TISSUE = 540.0     # ΔR2* per unit tissue concentration
KAPPA_ARTERY = 60.0      # ΔR2* per unit arterial concentration (blood relaxivity differs)
K2_RIM = 0.15            # T1-leakage strength in the enhancing rim
DSC_TR, DSC_TE, DSC_FRAMES = 1.5, 0.030, 60
DSC_SNR = 80.0
MOTION_FRAME = 35

TUMOUR_CENTRE_MM = np.array([32.0, -12.0, 22.0])  # MNI world: +x = subject right
R_CORE, R_RIM, R_EDEMA = 7.0, 14.0, 20.0
ARTERIES = [(-36.0, 4.0), (36.0, 4.0), (-12.0, -40.0)]  # (x, y) of vertical vessels, mm
ARTERY_RADIUS = 1.8


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------

def rigid(rx_deg: float, ry_deg: float, rz_deg: float, t_mm) -> np.ndarray:
    rx, ry, rz = np.deg2rad([rx_deg, ry_deg, rz_deg])
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    M = np.eye(4)
    M[:3, :3] = Rz @ Ry @ Rx
    M[:3, 3] = t_mm
    return M


def about_point(M: np.ndarray, centre) -> np.ndarray:
    """Rigid transform M applied about ``centre`` instead of the origin."""
    T, Ti = np.eye(4), np.eye(4)
    T[:3, 3], Ti[:3, 3] = centre, -np.asarray(centre)
    return T @ M @ Ti


def make_grid_affine(voxel_mm, shape, centre_mm, rotation=np.eye(4), flip_x=False) -> np.ndarray:
    A = np.diag([*voxel_mm, 1.0])
    if flip_x:
        A[0, 0] *= -1
    A = rotation @ A
    centre_vox = (np.asarray(shape) - 1) / 2.0
    A[:3, 3] = np.asarray(centre_mm) - A[:3, :3] @ centre_vox
    return A


def sample(volume: np.ndarray, vol_affine: np.ndarray, grid_affine: np.ndarray, grid_shape,
           world_map: np.ndarray = np.eye(4), order: int = 1, supersample=(1, 1, 1)) -> np.ndarray:
    """Resample ``volume`` onto a grid. Content at grid world p comes from template world ``world_map @ p``.

    ``supersample`` averages several points per voxel (partial-volume effect).
    """
    offsets = [((np.arange(n) + 0.5) / n - 0.5) for n in supersample]
    inv = np.linalg.inv(vol_affine) @ world_map @ grid_affine
    ii, jj, kk = np.meshgrid(*[np.arange(n, dtype=np.float32) for n in grid_shape], indexing="ij")
    out = np.zeros(grid_shape, dtype=np.float32)
    count = 0
    for oi in offsets[0]:
        for oj in offsets[1]:
            for ok in offsets[2]:
                pts = np.stack([ii + oi, jj + oj, kk + ok, np.ones_like(ii)]).reshape(4, -1)
                vox = (inv @ pts)[:3]
                out += ndimage.map_coordinates(volume, vox, order=order, mode="constant", cval=0.0).reshape(grid_shape)
                count += 1
    return out / count


def world_coords(affine: np.ndarray, shape) -> np.ndarray:
    ii, jj, kk = np.meshgrid(*[np.arange(n, dtype=np.float32) for n in shape], indexing="ij")
    pts = np.stack([ii, jj, kk, np.ones_like(ii)]).reshape(4, -1)
    return (affine @ pts)[:3].reshape(3, *shape)


def save(data: np.ndarray, affine: np.ndarray, path: Path, tr: float | None = None, dtype=np.float32) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(np.asarray(data, dtype=dtype), affine)
    img.set_qform(affine, code=1)
    img.set_sform(affine, code=1)
    img.header.set_xyzt_units("mm", "sec")
    if tr is not None and data.ndim == 4:
        img.header.set_zooms(img.header.get_zooms()[:3] + (tr,))
    nib.save(img, str(path))


def to_int16(data: np.ndarray, scale: float = 1.0) -> np.ndarray:
    return np.clip(np.round(data * scale), 0, 32767).astype(np.int16)


# ---------------------------------------------------------------------------
# anatomy
# ---------------------------------------------------------------------------

def fsl_standard_dir() -> Path:
    if not os.environ.get("FSLDIR") and os.environ.get("CONDA_PREFIX"):
        os.environ["FSLDIR"] = os.environ["CONDA_PREFIX"]
    os.environ.setdefault("FSLOUTPUTTYPE", "NIFTI_GZ")
    for root in (os.environ.get("FSLDIR"), os.environ.get("CONDA_PREFIX")):
        if root and (Path(root) / "data" / "standard" / "MNI152_T1_1mm.nii.gz").exists():
            return Path(root) / "data" / "standard"
    raise SystemExit("MNI152 template not found: install fsl-data_standard (see environment.yml)")


def tissue_fractions(std_dir: Path, work: Path) -> dict:
    """FAST partial-volume maps on the MNI brain + synthetic tumour/arteries (all on the MNI 1 mm grid)."""
    head_img = nib.load(str(std_dir / "MNI152_T1_1mm.nii.gz"))
    brain_img = std_dir / "MNI152_T1_1mm_brain.nii.gz"
    prefix = work / "mni_fast"
    if not Path(f"{prefix}_pve_2.nii.gz").exists():
        print("[synthetic] FAST tissue segmentation of the MNI template ...", flush=True)
        subprocess.run(["fast", "-t", "1", "-n", "3", "-o", str(prefix), str(brain_img)], check=True)
    csf, gm, wm = (nib.load(f"{prefix}_pve_{i}.nii.gz").get_fdata(dtype=np.float32) for i in range(3))

    affine = head_img.affine
    head = head_img.get_fdata(dtype=np.float32)
    brain_mask = nib.load(str(std_dir / "MNI152_T1_1mm_brain_mask.nii.gz")).get_fdata() > 0.5
    head_mask = ndimage.binary_fill_holes(ndimage.binary_closing(head > 0.08 * head.max(), iterations=3))

    xyz = world_coords(affine, head.shape)
    dist = np.linalg.norm(xyz - TUMOUR_CENTRE_MM[:, None, None, None], axis=0)
    soft = lambda r: np.clip(r + 0.5 - dist, 0.0, 1.0)  # noqa: E731  1 mm soft edge
    core = soft(R_CORE) * brain_mask
    rim = (soft(R_RIM) - soft(R_CORE)) * brain_mask
    edema = (soft(R_EDEMA) - soft(R_RIM)) * brain_mask

    artery = np.zeros_like(head)
    for ax, ay in ARTERIES:
        r = np.hypot(xyz[0] - ax, xyz[1] - ay)
        artery = np.maximum(artery, np.clip(ARTERY_RADIUS + 0.5 - r, 0, 1) * ((xyz[2] > -20) & (xyz[2] < 45)))
    artery *= brain_mask

    tumour = core + rim
    tissue_scale = 1.0 - np.clip(tumour + artery, 0, 1)
    edema_frac = edema * (gm + wm) * tissue_scale
    frac = {
        "gm": gm * tissue_scale * (1 - edema),
        "wm": wm * tissue_scale * (1 - edema),
        "csf": csf * tissue_scale,
        "edema": edema_frac,
        "rim": rim * (1 - artery),
        "core": core * (1 - artery),
        "artery": artery,
    }
    frac["scalp"] = (head_mask & ~brain_mask).astype(np.float32)
    return {"frac": frac, "affine": affine, "head": head, "brain_mask": brain_mask, "head_mask": head_mask}


def bias_field(shape, strength: float = 0.25) -> np.ndarray:
    g = [np.linspace(-1, 1, n, dtype=np.float32) for n in shape]
    x, y, z = np.meshgrid(*g, indexing="ij")
    return (1.0 + strength * (0.8 * x + 0.5 * y * y - 0.4 * z + 0.3 * x * z)).astype(np.float32)


# ---------------------------------------------------------------------------
# DSC signal model
# ---------------------------------------------------------------------------

def gamma_variate(t, t0, alpha, beta):
    s = np.clip((t - t0) / beta, 0, None)
    g = s ** alpha * np.exp(-s)
    return g / g.max()


def arterial_input(t: np.ndarray) -> np.ndarray:
    first = gamma_variate(t, 10.5, 3.0, 1.4)
    recirc = 0.18 * gamma_variate(t, 21.0, 3.0, 3.0)
    steady = 0.06 * np.clip(1 - np.exp(-(t - 24.0) / 8.0), 0, None)
    return first + recirc + steady


def tissue_curve(ca_fine: np.ndarray, dt: float, cbv: float, cbf: float | None) -> np.ndarray:
    """Concentration (per unit tissue fraction) from the indicator-dilution model."""
    if cbf is None:          # artery: blood itself
        return ca_fine.copy()
    if cbv == 0.0:
        return np.zeros_like(ca_fine)
    cbv_frac = cbv / 100.0
    mtt = cbv / cbf * 60.0
    t = np.arange(ca_fine.size) * dt
    residue = np.exp(-t / mtt)
    return (cbv_frac / mtt) * np.convolve(ca_fine, residue)[: ca_fine.size] * dt


def dsc_curves() -> tuple[dict, np.ndarray, np.ndarray]:
    dt = 0.05
    t_fine = np.arange(0, DSC_FRAMES * DSC_TR, dt)
    ca = arterial_input(t_fine)
    pick = np.round(np.arange(DSC_FRAMES) * DSC_TR / dt).astype(int)
    curves = {}
    for name, (cbv, cbf, _) in TISSUE.items():
        kappa = KAPPA_ARTERY if name == "artery" else KAPPA_TISSUE
        curves[name] = kappa * tissue_curve(ca, dt, cbv, cbf)[pick]
    return curves, ca[pick], np.arange(DSC_FRAMES) * DSC_TR


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out-bids", type=Path, default=Path("examples/synthetic_bids"))
    parser.add_argument("--out-truth", type=Path, default=Path("examples/synthetic_ground_truth"))
    parser.add_argument("--cache-dir", type=Path, default=Path("examples/.cache"),
                        help="Keeps the MNI FAST segmentation between runs")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rng = np.random.default_rng(RNG_SEED)
    std = fsl_standard_dir()
    bids_session = args.out_bids / SUBJECT / SESSION
    truth = args.out_truth
    for directory in (args.out_bids, truth):
        if directory.exists():
            shutil.rmtree(directory)
    truth.mkdir(parents=True)

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    anat = tissue_fractions(std, args.cache_dir)
    frac, A_mni, head = anat["frac"], anat["affine"], anat["head"]
    brain_centre = world_coords(A_mni, head.shape)[:, anat["brain_mask"]].mean(axis=1)

    # ---- T1c (reference grid = MNI 1 mm) -----------------------------------
    print("[synthetic] T1c / T1w / FLAIR", flush=True)
    wm_level = float(np.median(head[frac["wm"] > 0.9]))
    tumour_any = np.clip(frac["rim"] + frac["core"], 0, 1)
    t1c = head * (1 - tumour_any - frac["artery"]) \
        + frac["rim"] * 1.55 * wm_level + frac["core"] * 0.35 * wm_level + frac["artery"] * 1.7 * wm_level
    t1c = t1c * (1 - 0.15 * frac["edema"])
    t1c = t1c * bias_field(head.shape) + rng.normal(0, 0.01 * wm_level, head.shape)
    save(to_int16(np.clip(t1c, 0, None)), A_mni, bids_session / "anat" / f"{SUBJECT}_{SESSION}_ce-gadolinium_T1w.nii.gz", dtype=np.int16)

    # ---- T1w pre-contrast: same anatomy, different head pose ---------------
    pose_t1 = about_point(rigid(3, -2, 5, (4, -3, 2)), brain_centre)
    t1_pre = head * (1 - tumour_any) + frac["rim"] * 0.9 * wm_level + frac["core"] * 0.35 * wm_level
    t1_pre = sample(t1_pre * bias_field(head.shape, 0.15), A_mni, A_mni, head.shape, pose_t1)
    save(to_int16(t1_pre), A_mni, bids_session / "anat" / f"{SUBJECT}_{SESSION}_T1w.nii.gz", dtype=np.int16)

    # ---- FLAIR (1 x 1 x 3 mm) ----------------------------------------------
    flair_hr = 400 * (0.75 * frac["gm"] + 0.55 * frac["wm"] + 0.08 * frac["csf"] + 1.25 * frac["edema"]
                      + 1.0 * frac["rim"] + 0.5 * frac["core"] + 0.3 * frac["artery"] + 0.45 * frac["scalp"])
    flair_shape = (180, 216, 60)
    A_flair = make_grid_affine((1.0, 1.0, 3.0), flair_shape, brain_centre, flip_x=True)
    pose_flair = about_point(rigid(-4, 3, -3, (-3, 4, -2)), brain_centre)
    flair = sample(flair_hr, A_mni, A_flair, flair_shape, pose_flair, supersample=(1, 1, 3))
    flair = flair * bias_field(flair_shape, 0.2) + rng.normal(0, 4, flair_shape)
    save(to_int16(np.clip(flair, 0, None)), A_flair, bids_session / "anat" / f"{SUBJECT}_{SESSION}_FLAIR.nii.gz", dtype=np.int16)

    # ---- DSC ----------------------------------------------------------------
    print("[synthetic] DSC perfusion (60 frames)", flush=True)
    dsc_shape = (112, 112, 30)
    oblique = rigid(6, 0, -4, (0, 0, 0))
    A_dsc = make_grid_affine((2.0, 2.0, 4.0), dsc_shape, brain_centre + np.array([0, 0, 10.0]), oblique, flip_x=True)
    pose_dsc = about_point(rigid(2.5, -3.0, 4.0, (3.0, -4.0, 2.5)), brain_centre)
    motion = about_point(rigid(0.8, 0.0, 1.2, (1.2, -0.8, 0.5)), brain_centre)  # patient moves at frame 35

    curves, aif_true, times = dsc_curves()
    class_names = list(TISSUE)

    def dsc_fractions(pose: np.ndarray) -> dict:
        return {n: sample(frac[n], A_mni, A_dsc, dsc_shape, pose, supersample=(2, 2, 4)) for n in class_names}

    frac_dsc = dsc_fractions(pose_dsc)
    frac_dsc_moved = dsc_fractions(pose_dsc @ motion)

    ref_curve = curves["wm"]
    leak = K2_RIM * np.cumsum(ref_curve) * DSC_TR
    def series(fr: dict, frames: range) -> np.ndarray:
        s0 = sum(fr[n] * TISSUE[n][2] for n in class_names) * 1000.0
        out = np.zeros((*dsc_shape, len(frames)), dtype=np.float32)
        for k, f in enumerate(frames):
            dr2 = sum(fr[n] * curves[n][f] for n in class_names) - fr["rim"] * leak[f]
            out[..., k] = s0 * np.exp(-DSC_TE * dr2)
        return out

    dsc = np.concatenate([series(frac_dsc, range(0, MOTION_FRAME)),
                          series(frac_dsc_moved, range(MOTION_FRAME, DSC_FRAMES))], axis=3)
    dsc += rng.normal(0, 1000.0 / DSC_SNR, dsc.shape)
    dsc_path = bids_session / "perf" / f"{SUBJECT}_{SESSION}_dsc.nii.gz"
    save(to_int16(np.abs(dsc)), A_dsc, dsc_path, tr=DSC_TR, dtype=np.int16)
    dsc_path.with_suffix("").with_suffix(".json").write_text(json.dumps(
        {"RepetitionTime": DSC_TR, "EchoTime": DSC_TE, "MagneticFieldStrength": 3,
         "PulseSequenceType": "Gradient Echo EPI", "ContrastBolusIngredient": "GADOLINIUM"}, indent=2))

    # ---- DCE (16 frames) ----------------------------------------------------
    print("[synthetic] DCE / DWI", flush=True)
    dce_shape = (96, 112, 40)
    A_dce = make_grid_affine((2.0, 2.0, 3.0), dce_shape, brain_centre, flip_x=True)
    pose_dce = about_point(rigid(-2, 2, 3, (2, 3, -3)), brain_centre)
    t1w_lr = sample(head * (1 - tumour_any) + 0.9 * wm_level * tumour_any, A_mni, A_dce, dce_shape, pose_dce, supersample=(2, 2, 3))
    rim_lr = sample(frac["rim"], A_mni, A_dce, dce_shape, pose_dce, supersample=(2, 2, 3))
    vessel_lr = sample(frac["artery"], A_mni, A_dce, dce_shape, pose_dce, supersample=(2, 2, 3))
    dce = np.zeros((*dce_shape, 16), dtype=np.float32)
    for f in range(16):
        t = f * 6.0
        uptake = 0.0 if t < 18 else 1 - np.exp(-(t - 18) / 40.0)
        vessel = 0.0 if t < 18 else np.exp(-(t - 18) / 60.0)
        dce[..., f] = t1w_lr * (1 + 0.9 * rim_lr * uptake + 1.5 * vessel_lr * vessel)
    dce = dce * bias_field(dce_shape, 0.2)[..., None] + rng.normal(0, 0.01 * wm_level, dce.shape)
    save(to_int16(np.clip(dce, 0, None)), A_dce, bids_session / "perf" / f"{SUBJECT}_{SESSION}_dce.nii.gz", tr=6.0, dtype=np.int16)

    # ---- DWI (b0 + 6 directions) -------------------------------------------
    dwi_shape = (88, 104, 60)
    A_dwi = make_grid_affine((2.5, 2.5, 2.5), dwi_shape, brain_centre, flip_x=True)
    pose_dwi = about_point(rigid(3, -3, -2, (-2, 2, 3)), brain_centre)
    b0_props = {"gm": (1.1, 0.8), "wm": (0.9, 0.7), "csf": (2.0, 3.0), "edema": (1.4, 1.4),
                "rim": (1.2, 1.0), "core": (1.6, 1.8), "artery": (0.6, 1.0), "scalp": (0.5, 0.5)}
    fr_dwi = {n: sample(frac[n], A_mni, A_dwi, dwi_shape, pose_dwi, supersample=(2, 2, 2)) for n in b0_props}
    b0 = sum(fr_dwi[n] * p[0] for n, p in b0_props.items()) * 800
    adc = sum(fr_dwi[n] * p[0] * p[1] for n, p in b0_props.items()) / np.maximum(
        sum(fr_dwi[n] * p[0] for n, p in b0_props.items()), 1e-3)
    bvecs = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.707, 0.707, 0], [0.707, 0, 0.707], [0, 0.707, 0.707]])
    dwi = np.stack([b0] + [b0 * np.exp(-1.0 * adc) for _ in bvecs], axis=3)
    dwi += rng.normal(0, 8, dwi.shape)
    dwi_path = bids_session / "dwi" / f"{SUBJECT}_{SESSION}_acq-dti_dwi.nii.gz"
    save(to_int16(np.abs(dwi)), A_dwi, dwi_path, dtype=np.int16)
    dwi_path.with_suffix("").with_suffix(".bval").write_text(" ".join(["0"] + ["1000"] * 6) + "\n")
    bvec_cols = np.vstack([np.zeros((1, 3)), bvecs]).T
    dwi_path.with_suffix("").with_suffix(".bvec").write_text("\n".join(" ".join(f"{v:.4f}" for v in row) for row in bvec_cols) + "\n")

    (args.out_bids / "dataset_description.json").write_text(json.dumps(
        {"Name": "Synthetic brain-tumour phantom (MNI152-based)", "BIDSVersion": "1.10.0", "DatasetType": "raw"}, indent=2))

    # ---- ground truth --------------------------------------------------------
    print("[synthetic] ground truth", flush=True)
    wm_cbv, wm_cbf = TISSUE["wm"][0], TISSUE["wm"][1]
    tissue_classes = [n for n in class_names if n not in ("artery", "scalp")]
    cbv_true = sum(frac_dsc[n] * TISSUE[n][0] for n in tissue_classes)
    cbf_true = sum(frac_dsc[n] * TISSUE[n][1] for n in tissue_classes)
    brain_frac = sum(frac_dsc[n] for n in tissue_classes) + frac_dsc["artery"]
    for name, data in (
        ("rCBV_true", cbv_true / wm_cbv),
        ("rCBF_true", cbf_true / wm_cbf),
        ("MTT_true_s", np.where(cbf_true > 0, cbv_true / np.maximum(cbf_true, 1e-6) * 60, 0)),
        ("K2_true", frac_dsc["rim"] * K2_RIM),
        ("brain_fraction", brain_frac),
        *[(f"frac_{n}", frac_dsc[n]) for n in class_names],
    ):
        save(data, A_dsc, truth / "dsc_space" / f"{name}.nii.gz")
    save((tumour_any > 0.5).astype(np.uint8), A_mni, truth / "t1c_space" / "tumour_mask.nii.gz", dtype=np.uint8)
    save(anat["brain_mask"].astype(np.uint8), A_mni, truth / "t1c_space" / "brain_mask.nii.gz", dtype=np.uint8)

    (truth / "ground_truth.json").write_text(json.dumps({
        "tissue_parameters": {k: {"CBV_ml_100g": v[0], "CBF_ml_100g_min": v[1]} for k, v in TISSUE.items()},
        "expected_relative_to_wm": {
            n: {"rCBV": TISSUE[n][0] / wm_cbv, "rCBF": TISSUE[n][1] / wm_cbf,
                "MTT_s": TISSUE[n][0] / TISSUE[n][1] * 60}
            for n in ("gm", "wm", "edema", "rim", "core")
        },
        "poses_world_map": {"T1w": pose_t1.tolist(), "FLAIR": pose_flair.tolist(), "dsc": pose_dsc.tolist(),
                            "dce": pose_dce.tolist(), "dwi": pose_dwi.tolist()},
        "tumour": {"centre_mm": TUMOUR_CENTRE_MM.tolist(), "side": "right",
                   "radii_mm": {"core": R_CORE, "rim": R_RIM, "edema": R_EDEMA}},
        "dsc": {"TR_s": DSC_TR, "TE_s": DSC_TE, "frames": DSC_FRAMES, "snr": DSC_SNR,
                "motion_from_frame": MOTION_FRAME, "k2_rim": K2_RIM,
                "pose_world_map": pose_dsc.tolist(), "motion_world_map": motion.tolist(),
                "aif_true": aif_true.tolist(), "times_s": times.tolist()},
    }, indent=2))
    print(f"[synthetic] BIDS dataset : {args.out_bids}")
    print(f"[synthetic] ground truth : {truth}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
