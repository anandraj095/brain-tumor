#!/usr/bin/env python3
"""Score pipeline outputs on the synthetic phantom against its ground truth.

Checks (acceptance thresholds in ``CRITERIA``):

* Skull stripping       - Dice of the HD-BET mask vs the template brain mask
* Registration          - target registration error (TRE, mm) over brain voxels for
                          every co-registered series, computed from the actual
                          FSL / ANTs transform files against the simulated head poses
* Hemisphere selection  - tumour side found automatically
* DSC quantification    - voxel-wise correlation and per-tissue error of rCBV / rCBF,
                          MTT contrast, AIF shape, and the effect of leakage correction
* QC                    - all automatic QC JSONs pass

Writes ``validation_report.json`` + ``validation_report.md`` and figures into --out-dir.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from scipy.io import loadmat  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import dsc_quantify as dq  # noqa: E402

SUB, SES = "sub-001", "ses-1"
CRITERIA = {
    "brain_mask_dice_min": 0.95,
    "tre_mm_max": 2.0,
    "rcbv_voxel_r_min": 0.85,
    "rcbf_voxel_r_min": 0.75,
    "rcbv_roi_rel_error_max": 0.15,
    "rcbf_roi_rel_error_max": 0.20,
    "mtt_gm_wm_ratio_rel_error_max": 0.20,
    "aif_shape_r_min": 0.95,
}
ROI_MIN_FRACTION = 0.6


def load(path: Path) -> np.ndarray:
    return nib.load(str(path)).get_fdata(dtype=np.float32)


def dice(a: np.ndarray, b: np.ndarray) -> float:
    return float(2 * np.sum(a & b) / max(np.sum(a) + np.sum(b), 1))


# ---------------------------------------------------------------------------
# registration error
# ---------------------------------------------------------------------------

def fsl_scaled_voxel(img: nib.Nifti1Image) -> np.ndarray:
    """FSL's voxel -> 'scaled mm' matrix (x flipped for neurologically stored images)."""
    zooms = img.header.get_zooms()[:3]
    M = np.diag([*zooms, 1.0])
    if np.linalg.det(img.affine[:3, :3]) > 0:
        M[0, 0] = -zooms[0]
        M[0, 3] = (img.shape[0] - 1) * zooms[0]
    return M


def flirt_world_map(mat: Path, src: nib.Nifti1Image, ref: nib.Nifti1Image) -> np.ndarray:
    """FLIRT matrix -> 4x4 map from source world (RAS mm) to reference world."""
    flirt = np.loadtxt(str(mat))
    return ref.affine @ np.linalg.inv(fsl_scaled_voxel(ref)) @ flirt @ fsl_scaled_voxel(src) @ np.linalg.inv(src.affine)


def ants_fixed_to_moving(mat: Path) -> np.ndarray:
    """ANTs/ITK affine (fixed LPS -> moving LPS) as a 4x4 RAS -> RAS matrix."""
    data = loadmat(str(mat))
    key = next(k for k in data if k.startswith("AffineTransform"))
    params = data[key].ravel()
    A, t, c = params[:9].reshape(3, 3), params[9:12], data["fixed"].ravel()
    lps = np.eye(4)
    lps[:3, :3], lps[:3, 3] = A, t + c - A @ c
    flip = np.diag([-1.0, -1.0, 1.0, 1.0])
    return flip @ lps @ flip


def tre(points_mm: np.ndarray, estimated: np.ndarray, true: np.ndarray) -> dict:
    p = np.vstack([points_mm, np.ones(points_mm.shape[1])])
    d = np.linalg.norm((estimated @ p - true @ p)[:3], axis=0)
    return {"mean_mm": float(d.mean()), "max_mm": float(d.max())}


def brain_points(mask_img: nib.Nifti1Image, step: int = 4) -> np.ndarray:
    idx = np.argwhere(np.asarray(mask_img.dataobj)[::step, ::step, ::step] > 0.5) * step
    return (mask_img.affine @ np.vstack([idx.T, np.ones(len(idx))]))[:3]


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate pipeline outputs on the synthetic phantom")
    parser.add_argument("--derivatives", type=Path, default=REPO / "examples" / "synthetic_output")
    parser.add_argument("--truth", type=Path, default=REPO / "examples" / "synthetic_ground_truth")
    parser.add_argument("--bids", type=Path, default=REPO / "examples" / "synthetic_bids")
    parser.add_argument("--out-dir", type=Path, default=None, help="Defaults to <derivatives>/validation")
    parser.add_argument("--export-docs", action="store_true",
                        help="Copy the QC/validation figures and report into docs/ (used by the README)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = args.out_dir or args.derivatives / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    gt = json.loads((args.truth / "ground_truth.json").read_text())
    d = args.derivatives
    results: dict = {"criteria": CRITERIA}
    checks: dict = {}

    # ---- skull stripping ----------------------------------------------------
    stem = f"{SUB}_{SES}_ce-gadolinium_T1w"
    mask = load(d / "skull_stripping" / SUB / SES / "anat" / f"{stem}_desc-brainmask.nii.gz") > 0.5
    true_mask_img = nib.load(str(args.truth / "t1c_space" / "brain_mask.nii.gz"))
    tumour = load(args.truth / "t1c_space" / "tumour_mask.nii.gz") > 0.5
    results["skull_stripping"] = {
        "dice": dice(mask, np.asarray(true_mask_img.dataobj) > 0.5),
        "tumour_retained_fraction": float(np.mean(mask[tumour])),
    }
    checks["skull_stripping_dice"] = results["skull_stripping"]["dice"] >= CRITERIA["brain_mask_dice_min"]

    # ---- registration (TRE) -------------------------------------------------
    t1c_img = nib.load(str(d / "bias_field_correction" / SUB / SES / "anat" / f"{stem}_desc-skullstrippedBiasCorrected.nii.gz"))
    pts = brain_points(true_mask_img)
    poses = {k: np.array(v) for k, v in gt["poses_world_map"].items()}
    reg = {}

    dsc_img = nib.load(str(args.bids / SUB / SES / "perf" / f"{SUB}_{SES}_dsc.nii.gz"))
    dsc_support = d / "outputs" / SUB / SES / "dsc" / "support"
    dsc2t1c = flirt_world_map(dsc_support / "dsc2t1c.mat", dsc_img.slicer[..., 0], t1c_img)
    # content at DSC world p shows template world pose·p  =>  ideal map is pose itself.
    # MCFLIRT aligns to the mean volume, i.e. between the pre- and post-motion poses.
    pre, post = poses["dsc"], poses["dsc"] @ np.array(gt["dsc"]["motion_world_map"])
    pts_dsc = np.linalg.solve(pre, np.vstack([pts, np.ones(pts.shape[1])]))[:3]
    reg["DSC"] = min((tre(pts_dsc, dsc2t1c, pose) for pose in (pre, post)), key=lambda r: r["mean_mm"])

    work = d / "workspaces" / "registration_coregistration" / SUB / SES
    for label, stem_name, pose_key in (
        ("T1w", f"{SUB}_{SES}_T1w", "T1w"),
        ("FLAIR", f"{SUB}_{SES}_FLAIR", "FLAIR"),
        ("DCE", f"{SUB}_{SES}_dce", "dce"),
        ("DWI", f"{SUB}_{SES}_acq-dti_dwi", "dwi"),
    ):
        mat = work / f"{stem_name}_to_T1c_0GenericAffine.mat"
        if not mat.exists():
            reg[label] = {"mean_mm": float("nan"), "max_mm": float("nan"), "missing": True}
            continue
        # ANTs maps T1c world -> moving world; ideal moving point is pose⁻¹·p.
        reg[label] = tre(pts, ants_fixed_to_moving(mat), np.linalg.inv(poses[pose_key]))
    results["registration_tre"] = reg
    for label, r in reg.items():
        checks[f"tre_{label}"] = bool(r["mean_mm"] <= CRITERIA["tre_mm_max"])

    # ---- hemisphere ---------------------------------------------------------
    hemi = json.loads((dsc_support / "hemisphere_selection.json").read_text())
    results["hemisphere"] = hemi
    checks["tumour_side_detected"] = hemi["tumor_side"] == gt["tumour"]["side"]

    # ---- DSC maps -----------------------------------------------------------
    truth_dir = args.truth / "dsc_space"
    maps_dir = d / "outputs" / SUB / SES / "dsc" / "maps_native"
    est = {k: load(maps_dir / f"{k}.nii.gz") for k in ("rCBV", "rCBF", "MTT", "K2")}
    tr = {k: load(truth_dir / f"{k}.nii.gz") for k in ("rCBV_true", "rCBF_true", "MTT_true_s", "K2_true", "brain_fraction")}
    frac = {n: load(truth_dir / f"frac_{n}.nii.gz") for n in ("gm", "wm", "csf", "edema", "rim", "core", "artery")}
    est_brain = load(dsc_support / "brain_mask_in_DSC.nii.gz") > 0.5
    evaluable = est_brain & (tr["brain_fraction"] > 0.95) & (frac["artery"] < 0.01) & (frac["csf"] < 0.3)

    def corr(a, b):
        return float(np.corrcoef(a[evaluable], b[evaluable])[0, 1])

    dsc = {"n_voxels": int(evaluable.sum()),
           "rCBV_pearson_r": corr(est["rCBV"], tr["rCBV_true"]),
           "rCBF_pearson_r": corr(est["rCBF"], tr["rCBF_true"]),
           "K2_pearson_r": corr(est["K2"], tr["K2_true"])}

    roi = {}
    for name in ("gm", "wm", "edema", "rim", "core"):
        sel = evaluable & (frac[name] >= ROI_MIN_FRACTION)
        if sel.sum() < 5:
            continue
        roi[name] = {
            "n": int(sel.sum()),
            "rCBV_est": float(np.mean(est["rCBV"][sel])), "rCBV_true": float(np.mean(tr["rCBV_true"][sel])),
            "rCBF_est": float(np.mean(est["rCBF"][sel])), "rCBF_true": float(np.mean(tr["rCBF_true"][sel])),
            "MTT_est": float(np.mean(est["MTT"][sel])), "MTT_true_s": float(np.mean(tr["MTT_true_s"][sel])),
        }
        for k in ("rCBV", "rCBF"):
            roi[name][f"{k}_rel_error"] = abs(roi[name][f"{k}_est"] - roi[name][f"{k}_true"]) / roi[name][f"{k}_true"]
    dsc["roi"] = roi
    # Same convention as rCBV/rCBF: truth is the partial-volume-weighted value inside each ROI.
    gm_wm_est = roi["gm"]["MTT_est"] / roi["wm"]["MTT_est"]
    gm_wm_true = roi["gm"]["MTT_true_s"] / roi["wm"]["MTT_true_s"]
    dsc["mtt_gm_wm_ratio"] = {"estimated": gm_wm_est, "true": gm_wm_true,
                              "rel_error": abs(gm_wm_est - gm_wm_true) / gm_wm_true}

    # ---- AIF and leakage-correction ablation --------------------------------
    aif = json.loads((d / "outputs" / SUB / SES / "dsc" / "aif.json").read_text())
    aif_est, aif_true = np.array(aif["curve"]), np.array(gt["dsc"]["aif_true"])
    dsc["aif_shape_pearson_r"] = float(np.corrcoef(aif_est, aif_true)[0, 1])
    dsc["aif_peak_frame"] = {"estimated": int(np.argmax(aif_est)), "true": int(np.argmax(aif_true))}

    mc = next((d / "outputs" / SUB / SES / "dsc" / "internal_motion_correction").glob("*_desc-motioncorr_dsc.nii.gz"))
    signal = load(mc)
    nawm = (load(dsc_support / "NAWM_in_DSC.nii.gz") > 0.5) & est_brain
    baseline = aif["baseline_vols"]
    delta, _ = dq.compute_delta_r2star(signal, baseline, aif["te_ms"])
    window = (aif["bolus_window"]["start_index"], aif["bolus_window"]["end_index"])
    maps_nolc, _ = dq.compute_perfusion_maps(delta, aif_est.astype(np.float32), est_brain, aif["tr_s"], window)
    rcbv_nolc, _ = dq.normalize_by_nawm(maps_nolc["CBV"], nawm)
    rim_sel = evaluable & (frac["rim"] >= ROI_MIN_FRACTION)
    rim_true = float(np.mean(tr["rCBV_true"][rim_sel]))
    dsc["leakage_correction_ablation_rim_rCBV"] = {
        "true": rim_true,
        "without_correction": float(np.mean(rcbv_nolc[rim_sel])),
        "with_correction": float(np.mean(est["rCBV"][rim_sel])),
    }
    results["dsc"] = dsc

    checks["rCBV_voxel_r"] = dsc["rCBV_pearson_r"] >= CRITERIA["rcbv_voxel_r_min"]
    checks["rCBF_voxel_r"] = dsc["rCBF_pearson_r"] >= CRITERIA["rcbf_voxel_r_min"]
    for name in ("gm", "wm", "rim"):
        checks[f"rCBV_{name}"] = roi[name]["rCBV_rel_error"] <= CRITERIA["rcbv_roi_rel_error_max"]
        checks[f"rCBF_{name}"] = roi[name]["rCBF_rel_error"] <= CRITERIA["rcbf_roi_rel_error_max"]
    checks["MTT_gm_wm_ratio"] = dsc["mtt_gm_wm_ratio"]["rel_error"] <= CRITERIA["mtt_gm_wm_ratio_rel_error_max"]
    checks["AIF_shape"] = dsc["aif_shape_pearson_r"] >= CRITERIA["aif_shape_r_min"]
    lc = dsc["leakage_correction_ablation_rim_rCBV"]
    checks["leakage_correction_improves_rim"] = abs(lc["with_correction"] - rim_true) < abs(lc["without_correction"] - rim_true)

    # ---- pipeline QC JSONs --------------------------------------------------
    qc_dir = d / "outputs" / SUB / SES / "dsc" / "qc"
    qc = {name: json.loads((qc_dir / f"{name}.json").read_text()) for name in ("aif", "perfusion_sanity", "motion")}
    results["pipeline_qc"] = {
        "aif_passes": qc["aif"]["passes_qc"],
        "perfusion_sanity_passes": qc["perfusion_sanity"]["passes_qc"],
        "perfusion_sanity_failures": qc["perfusion_sanity"]["qc_failures"],
        "gm_wm_cbv_ratio": qc["perfusion_sanity"]["gm_wm_cbv_ratio"],
        "motion_max_fd_mm": qc["motion"]["max_fd_mm"],
        "motion_peak_frame": int(np.argmax(qc["motion"]["fd_mm"])),
    }
    checks["qc_aif"] = bool(qc["aif"]["passes_qc"])
    checks["qc_perfusion_sanity"] = bool(qc["perfusion_sanity"]["passes_qc"])
    checks["motion_event_detected"] = abs(results["pipeline_qc"]["motion_peak_frame"] - gt["dsc"]["motion_from_frame"]) <= 1

    summary = json.loads((d / "reports" / "preprocessing_summary.json").read_text())
    checks["pipeline_no_branch_errors"] = summary["total_errors"] == 0

    results["checks"] = {k: bool(v) for k, v in checks.items()}
    results["all_passed"] = all(checks.values())
    (out_dir / "validation_report.json").write_text(json.dumps(results, indent=2))
    write_markdown(results, out_dir / "validation_report.md")
    plot_scatter(est, tr, evaluable, frac, out_dir / "validation_scatter.png")

    if args.export_docs:
        export_docs(d, out_dir)

    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    print(f"\n{'ALL CHECKS PASSED' if results['all_passed'] else 'SOME CHECKS FAILED'} -> {out_dir}")
    return 0 if results["all_passed"] else 1


def export_docs(derivatives: Path, out_dir: Path) -> None:
    figures = REPO / "docs" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    visuals = derivatives / "outputs" / SUB / SES / "dsc" / "qc_visuals"
    for name in ("perfusion_maps", "motion", "aif", "registration"):
        shutil.copy2(visuals / f"{name}.png", figures / f"{name}.png")
    shutil.copy2(out_dir / "validation_scatter.png", figures / "validation_scatter.png")
    shutil.copy2(out_dir / "validation_report.md", REPO / "docs" / "VALIDATION.md")
    print(f"Exported figures to {figures}")


def write_markdown(r: dict, path: Path) -> None:
    lines = ["# Synthetic-phantom validation", ""]
    ss = r["skull_stripping"]
    lines += [f"**Skull stripping (HD-BET):** Dice {ss['dice']:.3f}, tumour retained {ss['tumour_retained_fraction']:.1%}", ""]
    lines += ["**Registration to T1c (target registration error over brain voxels)**", "",
              "| Series | mean TRE (mm) | max TRE (mm) |", "|---|---|---|"]
    lines += [f"| {k} | {v['mean_mm']:.2f} | {v['max_mm']:.2f} |" for k, v in r["registration_tre"].items()]
    h = r["hemisphere"]
    lines += ["", f"**Tumour side:** {h['tumor_side']} ({h['selected_by']}); NAWM reference: {h['contralateral_side']}", ""]
    dsc = r["dsc"]
    lines += [f"**DSC voxel-wise agreement** (n={dsc['n_voxels']}): rCBV r={dsc['rCBV_pearson_r']:.3f}, "
              f"rCBF r={dsc['rCBF_pearson_r']:.3f}, K2 r={dsc['K2_pearson_r']:.3f}; AIF shape r={dsc['aif_shape_pearson_r']:.3f}", "",
              "| Tissue | n | rCBV est | rCBV true | err | rCBF est | rCBF true | err |", "|---|---|---|---|---|---|---|---|"]
    for name, v in dsc["roi"].items():
        lines.append(f"| {name} | {v['n']} | {v['rCBV_est']:.2f} | {v['rCBV_true']:.2f} | {v['rCBV_rel_error']:.1%} "
                     f"| {v['rCBF_est']:.2f} | {v['rCBF_true']:.2f} | {v['rCBF_rel_error']:.1%} |")
    m = dsc["mtt_gm_wm_ratio"]
    lc = dsc["leakage_correction_ablation_rim_rCBV"]
    lines += ["", f"**MTT GM/WM ratio:** {m['estimated']:.2f} (true {m['true']:.2f})", "",
              f"**Leakage correction (enhancing rim rCBV):** true {lc['true']:.2f} | uncorrected {lc['without_correction']:.2f} "
              f"| corrected {lc['with_correction']:.2f}", "", "**Checks**", ""]
    lines += [f"- {'✅' if ok else '❌'} {name}" for name, ok in r["checks"].items()]
    path.write_text("\n".join(lines) + "\n")


def plot_scatter(est, tr, evaluable, frac, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    tissue = np.argmax(np.stack([frac[n] for n in ("gm", "wm", "edema", "rim", "core")]), axis=0)
    colours = np.array(["#4C72B0", "#55A868", "#8172B2", "#C44E52", "#CCB974"])
    labels = ["GM", "WM", "oedema", "enhancing rim", "necrotic core"]
    for ax, (e, t, title) in zip(axes, (("rCBV", "rCBV_true", "rCBV"), ("rCBF", "rCBF_true", "rCBF"))):
        x, y, c = tr[t][evaluable], est[e][evaluable], tissue[evaluable]
        for k, lab in enumerate(labels):
            sel = c == k
            ax.scatter(x[sel], y[sel], s=3, alpha=0.35, color=colours[k], label=lab, rasterized=True)
        lim = float(np.percentile(np.concatenate([x, y]), 99.95)) * 1.05
        ax.plot([0, lim], [0, lim], "k--", lw=1)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        r = np.corrcoef(x, y)[0, 1]
        ax.set_title(f"{title}: estimated vs ground truth (r = {r:.3f})")
        ax.set_xlabel("ground truth")
        ax.set_ylabel("pipeline estimate")
    axes[0].legend(markerscale=4, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
