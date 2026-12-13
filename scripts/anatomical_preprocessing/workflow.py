"""Session-level orchestration of the preprocessing and DSC perfusion pipeline.

For every BIDS subject/session:

1. Sequence inventory   - auto-detect available contrasts (T1, T1c, T2, FLAIR,
                          DSC, DCE, ASL, DWI, SWI, APT ...)
2. Reference (T1c)      - N4 -> HD-BET skull stripping -> N4 refined inside the brain mask
3. Other sequences      - bias field (one field per series), rigid motion correction
                          for 4D DCE, rigid+affine ANTs registration to T1c
4. DSC branch           - MCFLIRT motion correction, DSC<->T1c registration, FAST
                          tissue masks, contralateral NAWM, quantification
                          (``dsc_quantify.py``), maps resampled to T1c, QC JSON + figures
5. Reports              - per-session CSV, motion summary JSON, run summary JSON

Every branch is fault-isolated: a failure is logged in the session report and
the remaining branches still run.
"""
from __future__ import annotations

import shutil
import sys
import traceback
from pathlib import Path
from typing import Dict, List, Optional

from .bias_field_correction.n4_bias_field_correction import apply_bias_field, run_n4_anydim, run_n4_single
from .common.helpers import (
    ensure_dependencies,
    list_session_dirs,
    list_subject_dirs,
    log,
    relative_session_id,
    run_command,
    write_csv,
    write_json,
)
from .config import (
    DEFAULT_DERIV_DIR,
    DEFAULT_TUMOR_SIDE,
    DSC_DEFAULT_BASELINE_VOLS,
    PERFUSION_MOTION_REFERENCE_VOLUME_INDEX,
    PERFUSION_SEQUENCE_NAMES,
    REGISTRATION_SEQUENCE_NAMES,
    SEQUENCE_BY_NAME,
    SequenceSpec,
)
from .motion_correction.ants_motion_correction import extract_reference_volume, run_ants_motion_correction
from .motion_correction.fsl_mcflirt_motion_correction import run_mcflirt_dsc
from .nifti_utils.nifti_ops import (
    bids_derivative_name,
    make_representative_3d_volume,
    maybe_copy_dwi_sidecars,
    maybe_copy_json_sidecar,
    nifti_ndim,
    stem_nii_gz,
)
from .perfusion.dsc_processing import (
    build_dsc_support_files,
    get_te_milliseconds,
    get_tr_seconds,
    resample_dsc_maps_to_t1c,
)
from .registration_coregistration.ants_registration import apply_transform_to_image, run_registration
from .sequence_inventory.inventory import auto_detect_sequences, get_reference_image, write_inventory_reports
from .skull_stripping.hd_bet_skull_stripping import run_hd_bet

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
SESSION_REPORT_FIELDS = ["subject", "session", "step", "sequence", "status", "input", "output", "details"]


def task_session_dir(task_root: Path, subject: str, session: str) -> Path:
    return task_root / subject if session == "nosession" else task_root / subject / session


def task_output(session_dir: Path, input_nifti: Path, suffix: str) -> Path:
    """``<session_dir>/<modality>/<input-stem>_<suffix>.nii.gz``."""
    return session_dir / input_nifti.parent.name / f"{stem_nii_gz(input_nifti)}_{suffix}.nii.gz"


def bids_output(session_dir: Path, input_nifti: Path, *entities: str) -> Path:
    return session_dir / input_nifti.parent.name / bids_derivative_name(input_nifti, *entities)


class SessionReport:
    """Collects report rows and motion-correction entries for one session."""

    def __init__(self, subject: str, session: str) -> None:
        self.subject = subject
        self.session = session
        self.rows: List[Dict[str, str]] = []
        self.motion: List[Dict[str, object]] = []

    def add(self, step: str, sequence: str, status: str, input_path="", output_path="", details: str = "") -> None:
        self.rows.append(
            {
                "subject": self.subject,
                "session": self.session,
                "step": step,
                "sequence": sequence,
                "status": status,
                "input": str(input_path or ""),
                "output": str(output_path or ""),
                "details": details,
            }
        )

    def add_motion(self, sequence: str, status: str, **fields: object) -> None:
        self.motion.append({"sequence": sequence, "status": status, **{k: str(v) if isinstance(v, Path) else v for k, v in fields.items()}})


class AnatomicalPreprocessingRunner:
    def __init__(
        self,
        bids_dir: Path,
        derivatives_dir: Path = DEFAULT_DERIV_DIR,
        subject: Optional[str] = None,
        session: Optional[str] = None,
        device: str = "cpu",
        overwrite: bool = False,
        tumor_side: str = DEFAULT_TUMOR_SIDE,
    ) -> None:
        self.bids_dir = bids_dir.resolve()
        self.derivatives_dir = derivatives_dir.resolve()
        self.subject = subject
        self.session = session
        self.device = device
        self.overwrite = overwrite
        self.tumor_side = tumor_side

        d = self.derivatives_dir
        self.reports_dir = d / "reports"
        self.inventory_dir = self.reports_dir / "sequence_inventory"
        self.session_reports_dir = self.reports_dir / "session_processing_reports"
        self.motion_reports_dir = self.reports_dir / "motion_correction"
        self.skull_stripping_dir = d / "skull_stripping"
        self.bias_field_correction_dir = d / "bias_field_correction"
        self.motion_correction_dir = d / "motion_correction"
        self.registration_dir = d / "registration_coregistration"
        self.workspace_dir = d / "workspaces" / "registration_coregistration"
        self.motion_workspace_dir = d / "workspaces" / "motion_correction"
        self.outputs_dir = d / "outputs"

    # ------------------------------------------------------------------ run
    def run(self) -> int:
        if not self.bids_dir.exists():
            raise FileNotFoundError(f"BIDS directory does not exist: {self.bids_dir}")
        ensure_dependencies()
        subjects = list_subject_dirs(self.bids_dir, self.subject)
        if not subjects:
            raise FileNotFoundError(f"No matching subject directories found in {self.bids_dir}")

        processed = []
        n_errors = 0
        for subject_dir in subjects:
            sessions = list_session_dirs(subject_dir, self.session)
            if not sessions:
                log(f"[SKIP] No matching session found for {subject_dir.name}")
                continue
            for session_dir in sessions:
                report = self.process_session(subject_dir, session_dir)
                errors = sum(row["status"].startswith("error") for row in report.rows)
                n_errors += errors
                processed.append({"subject": report.subject, "session": report.session, "errors": errors})

        summary = {
            "bids_dir": str(self.bids_dir),
            "derivatives_dir": str(self.derivatives_dir),
            "subjects_requested": self.subject,
            "sessions_requested": self.session,
            "device": self.device,
            "tumor_side": self.tumor_side,
            "processed_sessions": processed,
            "total_errors": n_errors,
        }
        summary_path = self.reports_dir / "preprocessing_summary.json"
        write_json(summary_path, summary)
        log(f"[SUMMARY] {summary_path}")
        log(f"Pipeline finished: {len(processed)} session(s), {n_errors} branch error(s).")
        return 0 if n_errors == 0 else 2

    # -------------------------------------------------------------- session
    def process_session(self, subject_dir: Path, session_dir: Path) -> SessionReport:
        subject = subject_dir.name
        session = relative_session_id(session_dir, subject_dir)
        report = SessionReport(subject, session)

        dirs = {
            name: task_session_dir(root, subject, session)
            for name, root in (
                ("skull", self.skull_stripping_dir),
                ("bias", self.bias_field_correction_dir),
                ("motion", self.motion_correction_dir),
                ("registration", self.registration_dir),
                ("work", self.workspace_dir),
                ("motion_work", self.motion_workspace_dir),
                ("outputs", self.outputs_dir),
            )
        }
        for directory in dirs.values():
            directory.mkdir(parents=True, exist_ok=True)

        log("=" * 80)
        log(f"Processing {subject} / {session}")

        inventory = auto_detect_sequences(session_dir)
        write_inventory_reports(self.inventory_dir, subject, session, inventory)
        for item in inventory.values():
            report.add("sequence_inventory", item.sequence, "available" if item.available else "missing", item.path, "", item.details)

        reference_path = get_reference_image(inventory)
        if reference_path is None:
            report.add("reference_selection", "T1c", "skipped_missing_reference", details="No usable post-contrast T1 found.")
            log("[SKIP] No post-contrast T1 reference found; session skipped.")
            self.write_reports(report)
            return report

        try:
            reference = self.process_reference(reference_path, dirs, report)
        except Exception as exc:  # reference failure blocks every other branch
            report.add("reference_processing", "T1c", "error_session_aborted", reference_path, "", f"{type(exc).__name__}: {exc}")
            log(f"[ERROR] Reference processing failed: {exc}")
            log(traceback.format_exc())
            self.write_reports(report)
            return report

        for spec in (SEQUENCE_BY_NAME[name] for name in REGISTRATION_SEQUENCE_NAMES):
            item = inventory.get(spec.canonical_name)
            if item is None or not item.available or item.path is None:
                report.add("registration_coregistration", spec.report_label, "skipped_missing_sequence",
                           details=f"{spec.report_label} not available in this session.")
                if spec.canonical_name in PERFUSION_SEQUENCE_NAMES:
                    report.add_motion(spec.report_label, "missing_sequence")
                log(f"[SKIP] {spec.report_label}: sequence not found")
                continue
            try:
                if spec.canonical_name == "DSC":
                    self.process_dsc_branch(item.path, reference, dirs["outputs"], report)
                else:
                    self.process_registration_target(spec, item.path, reference, dirs, report)
            except Exception as exc:
                report.add("processing", spec.report_label, "error_but_pipeline_continues", item.path, "", f"{type(exc).__name__}: {exc}")
                if spec.canonical_name in PERFUSION_SEQUENCE_NAMES:
                    report.add_motion(spec.report_label, "error_but_pipeline_continues", details=str(exc))
                log(f"[ERROR] {spec.report_label}: {exc}")
                log(traceback.format_exc())

        self.write_reports(report)
        return report

    # ------------------------------------------------------------ reference
    def process_reference(self, reference_path: Path, dirs: Dict[str, Path], report: SessionReport) -> Dict[str, Path]:
        """N4 (whole head) -> HD-BET -> N4 again inside the brain mask."""
        reference = {
            "raw": reference_path,
            "head_n4": task_output(dirs["bias"], reference_path, "desc-biasCorrected"),
            "brain": task_output(dirs["skull"], reference_path, "desc-skullstripped"),
            "mask": task_output(dirs["skull"], reference_path, "desc-brainmask"),
            "brain_n4": task_output(dirs["bias"], reference_path, "desc-skullstrippedBiasCorrected"),
        }
        if not self.overwrite and all(reference[k].exists() for k in ("head_n4", "brain", "mask", "brain_n4")):
            report.add("reference_processing", "T1c", "skipped_existing_outputs", reference_path, reference["brain_n4"],
                       "Reference outputs exist. Use --overwrite to recompute.")
            log("[SKIP] Reference outputs already exist")
            return reference

        run_n4_single(reference_path, reference["head_n4"])
        maybe_copy_json_sidecar(reference_path, reference["head_n4"])
        report.add("bias_field_correction", "T1c", "processed", reference_path, reference["head_n4"],
                   "N4 on the whole-head T1c to improve skull-stripping robustness.")

        produced_brain, produced_mask = run_hd_bet(reference["head_n4"], reference["brain"], self.device)
        if produced_brain != reference["brain"]:
            shutil.move(str(produced_brain), reference["brain"])
        if produced_mask != reference["mask"]:
            shutil.move(str(produced_mask), reference["mask"])
        maybe_copy_json_sidecar(reference_path, reference["brain"])
        report.add("skull_stripping", "T1c", "processed", reference["head_n4"], reference["brain"],
                   f"HD-BET ({self.device}) brain extraction.")

        run_n4_single(reference["brain"], reference["brain_n4"], reference["mask"])
        maybe_copy_json_sidecar(reference_path, reference["brain_n4"])
        report.add("bias_field_correction", "T1c", "processed", reference["brain"], reference["brain_n4"],
                   "Second N4 pass restricted to the brain mask (registration target for all sequences).")
        log(f"[DONE] Reference: {reference['brain_n4']}")
        return reference

    # ------------------------------------------------------------------ DSC
    def process_dsc_branch(self, sequence_path: Path, reference: Dict[str, Path], outputs_session_dir: Path, report: SessionReport) -> None:
        if nifti_ndim(sequence_path) != 4:
            report.add("dsc_pipeline", "DSC", "skipped_not_4d", sequence_path, "", "DSC quantification requires a 4D series.")
            return

        root = outputs_session_dir / "dsc"
        sub = {name: root / name for name in ("internal_motion_correction", "support", "maps_native", "maps_t1c", "qc", "qc_visuals", "logs")}
        for directory in sub.values():
            directory.mkdir(parents=True, exist_ok=True)

        motion_output = sub["internal_motion_correction"] / bids_derivative_name(sequence_path, "desc-motioncorr")
        aif_json = root / "aif.json"
        prefix = f"{report.subject}_" if report.session == "nosession" else f"{report.subject}_{report.session}_"
        required = [
            motion_output,
            sub["support"] / "brain_mask_in_DSC.nii.gz",
            sub["maps_native"] / "rCBV.nii.gz",
            sub["maps_t1c"] / f"{prefix}rCBV.nii.gz",
            sub["qc"] / "motion.json",
            sub["qc_visuals"] / "perfusion_maps.png",
        ]
        if not self.overwrite and all(path.exists() for path in required):
            report.add("dsc_pipeline", "DSC", "skipped_existing_outputs", sequence_path, root, "Use --overwrite to recompute.")
            report.add_motion("DSC", "skipped_existing_outputs", input=sequence_path, motion_corrected_output=motion_output)
            log("[SKIP] DSC branch: outputs already exist")
            return

        # 1. Motion correction (raw series: DSC quantification uses S(t)/S0, so no bias correction needed)
        mc = run_mcflirt_dsc(sequence_path, motion_output, sub["logs"] / f"{stem_nii_gz(sequence_path)}_mcflirt.log")
        maybe_copy_json_sidecar(sequence_path, mc.output_path)
        report.add("motion_correction", "DSC", "processed", sequence_path, mc.output_path,
                   "FSL MCFLIRT (mean reference volume, normalised correlation cost).")
        report.add_motion("DSC", "processed", input=sequence_path, motion_corrected_output=mc.output_path,
                          motion_parameters=mc.par_path, reference_strategy=mc.reference_strategy)

        # 2. Registration, tissue masks and NAWM
        support = build_dsc_support_files(
            dsc_mc_path=mc.output_path,
            t1c_brain_path=reference["brain_n4"],
            t1c_brain_mask_path=reference["mask"],
            support_dir=sub["support"],
            t1c_head_path=reference["head_n4"],
            tumor_side=self.tumor_side,
        )
        report.add("dsc_support", "DSC", "processed", reference["mask"], support["nawm_in_dsc"],
                   "Mean DSC registered to T1c (FLIRT 6 dof, normMI); brain/GM/WM/contralateral NAWM masks in DSC space.")

        # 3. Quantification
        te_ms, tr_s = get_te_milliseconds(sequence_path), get_tr_seconds(sequence_path)
        run_command([
            sys.executable, str(SCRIPTS_DIR / "dsc_quantify.py"),
            "--dsc-4d", str(mc.output_path),
            "--brain-mask", str(support["brain_mask_in_dsc"]),
            "--nawm-mask", str(support["nawm_in_dsc"]),
            "--te-ms", str(te_ms), "--tr-s", str(tr_s),
            "--baseline-vols", str(DSC_DEFAULT_BASELINE_VOLS),
            "--out-dir", str(sub["maps_native"]),
            "--out-aif-json", str(aif_json),
            "--verbose",
        ])
        report.add("map_generation", "DSC", "processed", mc.output_path, sub["maps_native"],
                   f"CBV/rCBV/CBF/rCBF/MTT/Tmax/TTP/K2 (TE={te_ms:g} ms, TR={tr_s:g} s).")

        # 4. Maps -> T1c space
        resample_dsc_maps_to_t1c(sub["maps_native"], reference["brain_n4"], support["dsc2t1c_mat"], sub["maps_t1c"], prefix)
        report.add("registration_coregistration", "DSC maps", "processed", sub["maps_native"], sub["maps_t1c"],
                   "Perfusion maps resampled to the T1c grid with the DSC->T1c rigid transform.")

        # 5. QC
        self.run_dsc_qc(root, mc.par_path, aif_json, reference["brain_n4"], support, prefix)
        report.add("quality_control", "DSC", "processed", root, sub["qc"],
                   "Motion, AIF, registration checkerboard, perfusion sanity JSON + figures.")
        log(f"[DONE] DSC maps: {sub['maps_t1c']}")

    def run_dsc_qc(self, root: Path, motion_par: Path, aif_json: Path, reference_n4: Path, support: Dict[str, Path], prefix: str) -> None:
        qc, visuals, maps = root / "qc", root / "qc_visuals", root / "maps_native"
        qc_scripts = SCRIPTS_DIR / "qc"
        py = sys.executable
        for cmd in (
            [py, qc_scripts / "qc_motion.py", "--motion-par", motion_par, "--out-json", qc / "motion.json"],
            [py, qc_scripts / "qc_visual_motion.py", "--motion-par", motion_par, "--out-png", visuals / "motion.png"],
            [py, qc_scripts / "qc_aif.py", "--aif-json", aif_json, "--out-json", qc / "aif.json"],
            [py, qc_scripts / "qc_visual_aif.py", "--aif-json", aif_json, "--reference-volume", support["mean_dsc"],
             "--out-png", visuals / "aif.png"],
            [py, qc_scripts / "qc_visual_checkerboard.py", "--fixed", reference_n4, "--moving", support["mean_dsc_in_t1c"],
             "--out-png", visuals / "registration.png"],
            [py, qc_scripts / "qc_perfusion_sanity.py", "--cbv", maps / "CBV.nii.gz", "--nawm-mask", support["nawm_in_dsc"],
             "--gm-mask", support["gm_in_dsc"], "--wm-mask", support["wm_in_dsc"], "--out-json", qc / "perfusion_sanity.json"],
            [py, qc_scripts / "qc_visual_perfusion_maps.py", "--t1c", reference_n4, "--maps-dir", root / "maps_t1c",
             "--prefix", prefix, "--out-png", visuals / "perfusion_maps.png"],
        ):
            run_command(cmd)

    # ------------------------------------------------- generic registration
    def process_registration_target(
        self,
        spec: SequenceSpec,
        sequence_path: Path,
        reference: Dict[str, Path],
        dirs: Dict[str, Path],
        report: SessionReport,
    ) -> None:
        """Bias field -> (4D perfusion: rigid motion correction) -> rigid+affine registration to T1c.

        Two outputs on the T1c grid:
          registration_coregistration/...space-T1c_desc-registered       (intensities untouched)
          bias_field_correction/...space-T1c_desc-registeredBiasCorrected
        """
        label = spec.report_label
        stem = stem_nii_gz(sequence_path)
        work = dirs["work"]
        out_registered = task_output(dirs["registration"], sequence_path, "space-T1c_desc-registered")
        out_bias_corrected = task_output(dirs["bias"], sequence_path, "space-T1c_desc-registeredBiasCorrected")
        is_4d_perfusion = spec.canonical_name in PERFUSION_SEQUENCE_NAMES and nifti_ndim(sequence_path) == 4
        motion_output = bids_output(dirs["motion"], sequence_path, "desc-motioncorr")

        if not self.overwrite and out_registered.exists() and out_bias_corrected.exists() and (not is_4d_perfusion or motion_output.exists()):
            report.add("registration_coregistration", label, "skipped_existing_outputs", sequence_path, out_registered,
                       "Use --overwrite to recompute.")
            if is_4d_perfusion:
                report.add_motion(label, "skipped_existing_outputs", input=sequence_path, motion_corrected_output=motion_output)
            log(f"[SKIP] {label}: outputs already exist")
            return

        # 1. One bias field per series (estimated on the temporal mean for 4D data)
        bias_field = work / f"{stem}_biasfield.nii.gz"
        native_bias_corrected = work / f"{stem}_desc-biasCorrected.nii.gz"
        run_n4_anydim(sequence_path, native_bias_corrected, None, bias_field)

        # 2. Rigid motion correction of raw 4D perfusion data; reuse the same bias field afterwards
        moving_native = sequence_path
        if is_4d_perfusion:
            motion_ref = bids_output(dirs["motion_work"], sequence_path, "desc-motionref")
            extract_reference_volume(sequence_path, motion_ref, PERFUSION_MOTION_REFERENCE_VOLUME_INDEX)
            mc = run_ants_motion_correction(
                input_4d_path=sequence_path,
                output_4d_path=motion_output,
                reference_volume_path=motion_ref,
                work_prefix=dirs["motion_work"] / f"{stem}_motioncorr_",
                log_path=dirs["motion_work"] / "logs" / f"{stem}_motion_correction.log",
                reference_volume_index=PERFUSION_MOTION_REFERENCE_VOLUME_INDEX,
                interpolation=spec.interpolation,
            )
            maybe_copy_json_sidecar(sequence_path, motion_output)
            apply_bias_field(motion_output, bias_field, native_bias_corrected)
            moving_native = motion_output
            report.add("motion_correction", label, "processed", sequence_path, motion_output,
                       "antsMotionCorr rigid motion correction to the first (pre-contrast) frame.")
            report.add_motion(label, "processed", input=sequence_path, motion_corrected_output=motion_output,
                              reference_volume_index=mc.reference_volume_index, frames=mc.frames, log_file=mc.log_path)
        elif spec.canonical_name in PERFUSION_SEQUENCE_NAMES:
            report.add_motion(label, "skipped_not_4d", input=sequence_path)

        # 3. Register a representative 3D volume (b0 for DWI, temporal mean for other 4D) to T1c
        bval = sequence_path.with_suffix("").with_suffix(".bval")
        representative = work / f"{stem}_representative_volume.nii.gz"
        make_representative_3d_volume(native_bias_corrected, representative, spec.representative_strategy,
                                      bval if bval.exists() else None)
        # Fixed image = whole-head T1c: moving series still contain skull/scalp, and matching
        # head-to-head is far more robust than head-to-brain (same voxel grid as the brain image).
        affine_mat, _ = run_registration(reference["head_n4"], representative, work / f"{stem}_to_T1c_")

        # 4. Apply the same transform to the raw and the bias-corrected series
        apply_transform_to_image(moving_native, reference["brain_n4"], affine_mat, out_registered, spec.interpolation)
        apply_transform_to_image(native_bias_corrected, reference["brain_n4"], affine_mat, out_bias_corrected, spec.interpolation)
        for out in (out_registered, out_bias_corrected):
            maybe_copy_json_sidecar(sequence_path, out)
            if spec.canonical_name == "DTI_DWI":
                maybe_copy_dwi_sidecars(sequence_path, out)

        report.add("bias_field_correction", label, "processed", sequence_path, out_bias_corrected,
                   "Single N4 bias field (temporal mean for 4D) divided out of every frame.")
        report.add("registration_coregistration", label, "processed", sequence_path, out_registered,
                   "ANTs rigid + affine (Mattes MI) registration to the whole-head T1c; resampled on the T1c grid.")
        log(f"[DONE] {label}: {out_bias_corrected}")

    # -------------------------------------------------------------- reports
    def write_reports(self, report: SessionReport) -> None:
        name = f"{report.subject}_{report.session}"
        csv_path = self.session_reports_dir / f"{name}_processing_report.csv"
        write_csv(csv_path, report.rows, SESSION_REPORT_FIELDS)
        motion_path = self.motion_reports_dir / f"{name}_motion_correction_summary.json"
        write_json(motion_path, {"subject": report.subject, "session": report.session,
                                 "motion_correction_sequences": report.motion})
        log(f"[REPORT] {csv_path}")


def run_anatomical_preprocessing(
    bids_dir: Path,
    derivatives_dir: Path,
    subject: Optional[str] = None,
    session: Optional[str] = None,
    device: str = "cpu",
    overwrite: bool = False,
    tumor_side: str = DEFAULT_TUMOR_SIDE,
) -> int:
    return AnatomicalPreprocessingRunner(
        bids_dir=bids_dir,
        derivatives_dir=derivatives_dir,
        subject=subject,
        session=session,
        device=device,
        overwrite=overwrite,
        tumor_side=tumor_side,
    ).run()
