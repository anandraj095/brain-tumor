#!/usr/bin/env python3
"""DSC-MRI perfusion quantification (native DSC space).

Pipeline
--------
1. Signal -> ΔR2*(t) = -ln(S(t)/S0) / TE        (signed; S0 = pre-bolus baseline)
2. Automatic arterial input function (AIF) with physiological plausibility QC
3. Boxerman-Weisskoff leakage correction (K2 map) against a NAWM reference curve
4. Deconvolution with a zero-padded block-circulant matrix and oscillation-index
   regularised SVD (oSVD, Wu et al. 2003) -> delay-insensitive CBF and Tmax
5. CBV = ∫ΔR2*_tissue / ∫AIF over the first-pass window; MTT = CBV / CBF
6. rCBV / rCBF normalised to contralateral normal-appearing white matter

All maps are *relative* (no haematocrit / tissue-density calibration); rCBV and
rCBF are the clinically used quantities.

References
----------
Østergaard et al., MRM 1996 (SVD deconvolution)
Wu et al., MRM 2003 (block-circulant oSVD, delay insensitivity)
Boxerman et al., AJNR 2006 (leakage correction)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

EPS = 1e-6
MIN_AIF_POST_PEAK_SUPPORT_FRAMES = 3
AIF_SUPPORT_FRACTION = 0.05
BOLUS_RETURN_CONSECUTIVE_FRAMES = 2
# Tissue curves lag and are wider than the AIF: keep integrating this long
# after the AIF first pass has returned to baseline.
TISSUE_WINDOW_MARGIN_S = 6.0
MAX_PLAUSIBLE_RCBV = 15.0
MAX_PLAUSIBLE_MEAN_RCBV = 5.0
MIN_PLAUSIBLE_NAWM_CBV = 0.1
MIN_NAWM_POSITIVE_FRACTION = 0.5
OSVD_THRESHOLDS = np.round(np.arange(0.02, 0.42, 0.02), 3)

trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy>=2 renamed trapz


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DSC perfusion quantification")
    parser.add_argument("--dsc-4d", type=Path, required=True, help="Motion-corrected 4D DSC series")
    parser.add_argument("--brain-mask", type=Path, required=True, help="Brain mask in DSC space")
    parser.add_argument("--nawm-mask", type=Path, required=True, help="Contralateral NAWM mask in DSC space")
    parser.add_argument("--te-ms", type=float, required=True)
    parser.add_argument("--tr-s", type=float, required=True)
    parser.add_argument("--baseline-vols", type=int, default=8)
    parser.add_argument("--svd", choices=["osvd", "csvd"], default="osvd", help="SVD regularisation")
    parser.add_argument("--csvd-threshold", type=float, default=0.2, help="Fixed threshold for cSVD")
    parser.add_argument("--oi-threshold", type=float, default=0.095, help="Oscillation index target for oSVD")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--out-aif-json", type=Path, required=True)
    parser.add_argument("--output-prefix", type=str, default="")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def log(message: str, verbose: bool) -> None:
    if verbose:
        print(message, flush=True)


def load_bool_mask(path: Path, shape3d: tuple[int, int, int]) -> np.ndarray:
    data = nib.load(str(path)).get_fdata(dtype=np.float32)
    if data.shape[:3] != shape3d:
        raise ValueError(f"Mask shape mismatch for {path}: {data.shape[:3]} vs {shape3d}")
    return data > 0.5


def save_like(reference_img: nib.Nifti1Image, data: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = reference_img.header.copy()
    header.set_data_dtype(np.float32)
    header.set_data_shape(data.shape)
    nib.save(nib.Nifti1Image(data.astype(np.float32), reference_img.affine, header), str(output_path))


# ---------------------------------------------------------------------------
# Curve utilities
# ---------------------------------------------------------------------------

def smooth_curves(curves: np.ndarray) -> np.ndarray:
    """[0.25, 0.5, 0.25] temporal smoothing along the last axis."""
    if curves.shape[-1] < 3:
        return curves.astype(np.float32, copy=True)
    padded = np.pad(curves, ((0, 0), (1, 1)), mode="edge")
    return (0.25 * padded[:, :-2] + 0.5 * padded[:, 1:-1] + 0.25 * padded[:, 2:]).astype(np.float32)


def smooth_curve(curve: np.ndarray) -> np.ndarray:
    return smooth_curves(curve[np.newaxis, :])[0]


def percentile_rank(values: np.ndarray, invert: bool = False) -> np.ndarray:
    if values.size == 0:
        return values.astype(np.float32)
    order = np.argsort(values)
    ranks = np.empty_like(order, dtype=np.float32)
    ranks[order] = np.linspace(0.0, 1.0, values.size, dtype=np.float32)
    return 1.0 - ranks if invert else ranks


def full_width_half_max(curve: np.ndarray, tr_s: float) -> float:
    peak = float(np.max(curve))
    if peak <= 0.0:
        return 0.0
    above = np.flatnonzero(curve >= peak / 2.0)
    return float((above[-1] - above[0] + 1) * tr_s) if above.size else 0.0


# ---------------------------------------------------------------------------
# Step 1: baseline and ΔR2*
# ---------------------------------------------------------------------------

def adapt_baseline_vols(signal_4d: np.ndarray, brain_mask: np.ndarray, requested_baseline_vols: int) -> tuple[int, dict]:
    """Shorten the baseline window if the global bolus arrives before it ends."""
    curves = signal_4d[brain_mask]
    n_timepoints = signal_4d.shape[3]
    requested = max(3, min(int(requested_baseline_vols), max(n_timepoints - 2, 3)))
    if curves.size == 0:
        return requested, {"requested_baseline_vols": requested, "used_baseline_vols": requested}

    global_signal = np.median(curves, axis=0)
    window = global_signal[:requested]
    level = float(np.median(window))
    if level <= EPS:
        return requested, {"requested_baseline_vols": requested, "used_baseline_vols": requested}

    drop = (level - global_signal) / level
    threshold = max(0.03, 3.0 * float(np.std(window)) / level)
    onset = next(
        (i for i in range(2, n_timepoints - 1) if drop[i] >= threshold and drop[i + 1] >= 0.8 * threshold),
        None,
    )
    used = max(3, onset - 1) if onset is not None and onset < requested else requested
    return used, {
        "requested_baseline_vols": requested,
        "used_baseline_vols": int(used),
        "global_signal_drop_threshold": float(threshold),
        "estimated_global_bolus_onset_index": None if onset is None else int(onset),
    }


def baseline_start_index(baseline_vols: int) -> int:
    """Skip the first frame (not yet at T1 steady state) when the baseline is long enough."""
    return 1 if baseline_vols >= 5 else 0


def compute_delta_r2star(signal_4d: np.ndarray, baseline_vols: int, te_ms: float) -> tuple[np.ndarray, np.ndarray]:
    """Signed ΔR2* (1/s). Negative values are kept: they carry T1-leakage information."""
    start = baseline_start_index(baseline_vols)
    baseline = np.clip(np.mean(signal_4d[..., start:baseline_vols], axis=3), EPS, None)
    ratio = np.clip(signal_4d, EPS, None) / baseline[..., None]
    delta_r2 = -np.log(ratio) / (te_ms / 1000.0)
    delta_r2 = np.nan_to_num(delta_r2, nan=0.0, posinf=0.0, neginf=0.0)
    return delta_r2.astype(np.float32), baseline.astype(np.float32)


# ---------------------------------------------------------------------------
# Step 2: AIF
# ---------------------------------------------------------------------------

def detect_aif(
    delta_r2_4d: np.ndarray,
    brain_mask: np.ndarray,
    tr_s: float,
    baseline_vols: int,
) -> tuple[tuple[int, int, int], np.ndarray, dict]:
    """Pick arterial voxels: high, early, narrow first-pass peak with clean baseline and low tail."""
    coords = np.argwhere(brain_mask)
    curves = delta_r2_4d[brain_mask]
    if curves.size == 0:
        raise ValueError("Brain mask is empty; cannot detect AIF")

    smoothed = smooth_curves(np.clip(curves, 0.0, None))
    n_t = smoothed.shape[1]
    peaks = smoothed.max(axis=1)
    ttp = smoothed.argmax(axis=1)
    # Shape features are measured on the first pass only (peak − 6 s … peak + 10 s):
    # real AIFs have recirculation and a steady-state tail, so whole-series area/width
    # would reject genuine arteries in favour of tissue.
    frame = np.arange(n_t)[None, :]
    first_pass = (frame >= (ttp - int(round(6.0 / tr_s)))[:, None]) & (frame <= (ttp + int(round(10.0 / tr_s)))[:, None])
    first_pass_curves = np.where(first_pass, smoothed, 0.0)
    areas = trapezoid(first_pass_curves, dx=tr_s, axis=1)
    widths = np.array([full_width_half_max(c, tr_s) for c in first_pass_curves], dtype=np.float32)
    pre_mean = smoothed[:, :baseline_vols].mean(axis=1)
    pre_std = smoothed[:, :baseline_vols].std(axis=1)
    tail_start = max(baseline_vols, n_t - max(4, n_t // 5))
    late_tail = smoothed[:, tail_start:].mean(axis=1)
    peak_snr = np.maximum(peaks - pre_mean, 0.0) / np.maximum(pre_std, 0.05)
    area_per_peak = areas / np.maximum(peaks, EPS)

    earliest = max(2, baseline_vols // 2)
    latest = max(earliest + 1, n_t - 4)
    in_time = (ttp >= earliest) & (ttp <= latest)
    valid = (
        (peaks > np.percentile(peaks, 90))
        & in_time
        & (widths >= tr_s) & (widths <= 8.0)
        & (area_per_peak >= tr_s) & (area_per_peak <= 8.0)
        & (pre_mean <= 0.25 * np.maximum(peaks, EPS))
        & (late_tail <= 0.6 * np.maximum(peaks, EPS))
        & (peak_snr >= 3.0)
    )
    if not np.any(valid):
        valid = (peaks > np.percentile(peaks, 95)) & in_time & (peak_snr >= 2.0)
    if not np.any(valid):
        raise ValueError(
            "AIF detection failed: no voxel satisfied arterial plausibility criteria "
            "(check bolus timing, brain mask, or DSC signal quality)."
        )

    candidates = np.flatnonzero(valid)
    score = (
        3.0 * percentile_rank(peaks[valid])
        + 1.5 * percentile_rank(peak_snr[valid])
        + 1.0 * percentile_rank(widths[valid], invert=True)
        + 0.75 * percentile_rank(np.abs(late_tail[valid]), invert=True)
        + 0.5 * percentile_rank(ttp[valid], invert=True)
        + 0.5 * percentile_rank(areas[valid])
    )
    top_count = min(5, candidates.size)
    top = candidates[np.argsort(score)[-top_count:]]
    best_coord = tuple(int(v) for v in coords[candidates[int(np.argmax(score))]])

    start = baseline_start_index(baseline_vols)
    aif = np.median(curves[top], axis=0).astype(np.float32)
    aif -= float(np.mean(aif[start:baseline_vols]))
    aif = np.clip(smooth_curve(aif), 0.0, None)

    peak_idx = int(np.argmax(aif))
    peak = float(np.max(aif))
    support = AIF_SUPPORT_FRACTION * max(peak, EPS)
    above = np.flatnonzero(aif >= support)
    post_peak = int(np.sum(aif[peak_idx + 1:] >= support))
    failures = []
    if peak <= 0.0:
        failures.append("AIF peak is non-positive after baseline removal")
    if peak_idx < earliest:
        failures.append(f"AIF peak at frame {peak_idx} is earlier than the first plausible frame {earliest}")
    if above.size < 4:
        failures.append("AIF is too spike-like to be a physiological bolus")
    if post_peak < MIN_AIF_POST_PEAK_SUPPORT_FRAMES:
        failures.append("AIF has too few non-zero frames after the peak")

    metrics = {
        "peak": peak,
        "time_to_peak_index": peak_idx,
        "area": float(trapezoid(aif, dx=tr_s)),
        "fwhm_seconds": full_width_half_max(aif, tr_s),
        "late_tail_mean": float(np.mean(aif[tail_start:])),
        "peak_support_frames_above_5pct": int(above.size),
        "post_peak_support_frames_above_5pct": post_peak,
        "earliest_valid_peak_index": int(earliest),
        "n_candidate_voxels": int(candidates.size),
        "n_voxels_averaged": int(top_count),
        "voxels_averaged": [[int(v) for v in coords[i]] for i in top],
        "qc_failures": failures,
    }
    if failures:
        raise ValueError("Detected AIF failed physiologic QC: " + "; ".join(failures))
    return best_coord, aif, metrics


def detect_bolus_window(aif: np.ndarray, baseline_vols: int, tr_s: float) -> tuple[tuple[int, int], dict]:
    """First-pass window: from AIF arrival until the AIF returns to baseline (+ tissue margin)."""
    curve = np.clip(aif.astype(np.float32), 0.0, None)
    n = curve.size
    peak_idx = int(np.argmax(curve))
    threshold = max(AIF_SUPPORT_FRACTION * float(curve.max()), EPS)
    above = np.flatnonzero(curve >= threshold)

    pre_peak = above[above <= peak_idx]
    start = max(0, (int(pre_peak[0]) if pre_peak.size else min(peak_idx, baseline_vols)) - 1)

    aif_end = n - 1
    for idx in range(peak_idx + 1, n - BOLUS_RETURN_CONSECUTIVE_FRAMES + 1):
        if np.all(curve[idx:idx + BOLUS_RETURN_CONSECUTIVE_FRAMES] <= threshold):
            aif_end = idx
            break
    end = min(n - 1, aif_end + int(round(TISSUE_WINDOW_MARGIN_S / tr_s)))
    return (start, end), {
        "start_index": int(start),
        "aif_return_index": int(aif_end),
        "end_index": int(end),
        "n_frames": int(end - start + 1),
        "peak_index": peak_idx,
        "threshold_value": float(threshold),
        "tissue_margin_s": TISSUE_WINDOW_MARGIN_S,
    }


# ---------------------------------------------------------------------------
# Step 3: leakage correction
# ---------------------------------------------------------------------------

def build_leakage_reference_curve(delta_r2_4d, nawm_mask, brain_mask, baseline_vols) -> np.ndarray:
    ref_mask = nawm_mask if np.count_nonzero(nawm_mask) >= 20 else brain_mask
    ref_curves = delta_r2_4d[ref_mask]
    if ref_curves.size == 0:
        raise ValueError("Leakage reference mask is empty")
    start = baseline_start_index(baseline_vols)
    reference = np.median(ref_curves, axis=0).astype(np.float32)
    reference -= float(np.mean(reference[start:baseline_vols]))
    return np.clip(smooth_curve(reference), 0.0, None)


def estimate_k2_and_correct(delta_r2_4d, nawm_mask, brain_mask, tr_s, baseline_vols):
    """Boxerman-Weisskoff: ΔR2*(t) ≈ K1·ref(t) − K2·∫ref ⇒ corrected = ΔR2* + K2·∫ref.

    K2 > 0: T1-dominant leakage (signal rises, rCBV underestimated without correction).
    K2 < 0: T2*-dominant leakage.
    """
    curves = delta_r2_4d[brain_mask].astype(np.float32)
    reference = build_leakage_reference_curve(delta_r2_4d, nawm_mask, brain_mask, baseline_vols)
    cumulative = np.cumsum(reference) * tr_s
    fit_start = max(1, baseline_vols - 1)
    design = np.column_stack([reference[fit_start:], -cumulative[fit_start:]]).astype(np.float32)
    betas = np.linalg.pinv(design) @ curves[:, fit_start:].T
    k1, k2 = betas[0].astype(np.float32), betas[1].astype(np.float32)
    corrected = (curves + k2[:, None] * cumulative[None, :]).astype(np.float32)

    corrected_4d = np.zeros_like(delta_r2_4d, dtype=np.float32)
    corrected_4d[brain_mask] = corrected
    k2_map = np.zeros(delta_r2_4d.shape[:3], dtype=np.float32)
    k2_map[brain_mask] = k2
    metrics = {
        "fit_start_index": int(fit_start),
        "reference_curve_peak": float(reference.max()),
        "k2_mean": float(np.mean(k2)),
        "k2_std": float(np.std(k2)),
        "k1_mean": float(np.mean(k1)),
    }
    return corrected_4d, k2_map, reference, metrics


# ---------------------------------------------------------------------------
# Step 4/5: deconvolution and maps
# ---------------------------------------------------------------------------

def circulant_aif_matrix(aif: np.ndarray, tr_s: float) -> np.ndarray:
    """Zero-padded (length 2N) block-circulant convolution matrix (Wu et al. 2003).

    Zero padding prevents the tail of the convolution from wrapping around,
    and the circulant structure makes the estimated residue function
    insensitive to tracer arrival delay between AIF and tissue.
    """
    n = aif.size
    padded = np.concatenate([aif, np.zeros(n, dtype=np.float32)]) * tr_s
    idx = (np.arange(2 * n)[:, None] - np.arange(2 * n)[None, :]) % (2 * n)
    return padded[idx].astype(np.float64)


def oscillation_index(residue: np.ndarray) -> np.ndarray:
    """Wu et al. OI = Σ|f(k) − 2f(k−1) + f(k−2)| / (L · max f)."""
    second_diff = np.abs(residue[:, 2:] - 2.0 * residue[:, 1:-1] + residue[:, :-2]).sum(axis=1)
    fmax = np.maximum(residue.max(axis=1), EPS)
    return second_diff / (residue.shape[1] * fmax)


def deconvolve_residue(
    curves: np.ndarray,
    aif: np.ndarray,
    tr_s: float,
    method: str = "osvd",
    csvd_threshold: float = 0.2,
    oi_threshold: float = 0.095,
) -> tuple[np.ndarray, dict]:
    """Return CBF·R(t) for each curve (rows), length N, plus metrics."""
    n_vox, n_t = curves.shape
    matrix = circulant_aif_matrix(aif.astype(np.float32), tr_s)
    u, s, vt = np.linalg.svd(matrix)
    padded = np.concatenate([curves, np.zeros_like(curves)], axis=1).astype(np.float64)
    projected = padded @ u  # (n_vox, 2N): uᵀc for every voxel

    def residue_for(threshold: float) -> np.ndarray:
        s_inv = np.where(s >= threshold * s.max(), 1.0 / np.maximum(s, EPS), 0.0)
        return (projected * s_inv) @ vt  # V · S⁻¹ · Uᵀ c, row-vector form

    if method == "csvd":
        residue = residue_for(csvd_threshold)
        chosen = np.full(n_vox, csvd_threshold, dtype=np.float32)
    else:
        residue = np.empty_like(padded)
        chosen = np.full(n_vox, OSVD_THRESHOLDS[-1], dtype=np.float32)
        unresolved = np.ones(n_vox, dtype=bool)
        for threshold in OSVD_THRESHOLDS:
            candidate = residue_for(float(threshold))
            ok = unresolved & (oscillation_index(candidate) <= oi_threshold)
            residue[ok] = candidate[ok]
            chosen[ok] = threshold
            unresolved &= ~ok
            if not unresolved.any():
                break
        if unresolved.any():
            residue[unresolved] = candidate[unresolved]

    metrics = {
        "method": method,
        "max_singular_value": float(s.max()),
        "median_threshold": float(np.median(chosen)),
        "fraction_at_max_threshold": float(np.mean(chosen >= OSVD_THRESHOLDS[-1])) if method == "osvd" else 0.0,
    }
    return residue[:, :n_t].astype(np.float32), metrics


def compute_perfusion_maps(
    corrected_4d: np.ndarray,
    aif: np.ndarray,
    brain_mask: np.ndarray,
    tr_s: float,
    bolus_window: tuple[int, int],
    method: str = "osvd",
    csvd_threshold: float = 0.2,
    oi_threshold: float = 0.095,
) -> tuple[dict, dict]:
    curves = corrected_4d[brain_mask]
    residue, deconv_metrics = deconvolve_residue(curves, aif, tr_s, method, csvd_threshold, oi_threshold)

    cbf = np.maximum(residue.max(axis=1), 0.0)
    tmax = residue.argmax(axis=1).astype(np.float32) * tr_s

    start, end = bolus_window
    aif_area = max(float(trapezoid(aif[start:end + 1], dx=tr_s)), EPS)
    cbv = np.maximum(trapezoid(np.clip(curves[:, start:end + 1], 0.0, None), dx=tr_s, axis=1) / aif_area, 0.0)
    mtt = np.where(cbf > EPS, cbv / np.maximum(cbf, EPS), 0.0)
    ttp = smooth_curves(curves).argmax(axis=1).astype(np.float32) * tr_s

    maps = {}
    for name, values in (("CBV", cbv), ("CBF", cbf), ("MTT", mtt), ("Tmax", tmax), ("TTP", ttp)):
        volume = np.zeros(corrected_4d.shape[:3], dtype=np.float32)
        volume[brain_mask] = values
        maps[name] = volume
    metrics = {**deconv_metrics, "aif_area_first_pass": aif_area}
    return maps, metrics


# ---------------------------------------------------------------------------
# Step 6: normalisation and QC
# ---------------------------------------------------------------------------

def robust_nawm_statistics(map_3d: np.ndarray, nawm_mask: np.ndarray) -> dict:
    values = map_3d[nawm_mask]
    finite = values[np.isfinite(values)]
    positive = finite[finite > EPS]
    if finite.size == 0:
        raise ValueError("NAWM mask contains no finite voxels for normalisation")
    if positive.size < 20:
        raise ValueError("NAWM mask contains too few positive voxels for robust normalisation")
    lo, hi = np.percentile(positive, [10, 90])
    trimmed = positive[(positive >= lo) & (positive <= hi)]
    trimmed = trimmed if trimmed.size >= 10 else positive
    scale = float(np.mean(trimmed))
    if scale <= EPS:
        raise ValueError("NAWM normalisation scale collapsed to zero")
    return {
        "raw_mean": float(np.mean(finite)),
        "raw_median": float(np.median(finite)),
        "normalization_scale": scale,
        "normalization_method": "10-90 percentile trimmed mean in contralateral NAWM",
        "positive_fraction": float(positive.size / finite.size),
        "n_voxels": int(finite.size),
    }


def normalize_by_nawm(map_3d: np.ndarray, nawm_mask: np.ndarray) -> tuple[np.ndarray, dict]:
    stats = robust_nawm_statistics(map_3d, nawm_mask)
    return (map_3d / stats["normalization_scale"]).astype(np.float32), stats


def validate_outputs(aif, aif_metrics, rcbv_map, nawm_mask, cbv_nawm_stats, bolus_metrics, baseline_vols) -> list[str]:
    failures: list[str] = []
    peak_idx = int(np.argmax(aif)) if aif.size else 0
    if peak_idx < max(2, baseline_vols // 2):
        failures.append(f"AIF peak at frame {peak_idx} is implausibly early.")
    if int(aif_metrics.get("post_peak_support_frames_above_5pct", 0)) < MIN_AIF_POST_PEAK_SUPPORT_FRAMES:
        failures.append("AIF curve is mostly zero after the peak.")
    if int(bolus_metrics.get("n_frames", 0)) < 4:
        failures.append("First-pass bolus window is too short for stable CBV estimation.")
    if cbv_nawm_stats["raw_mean"] < MIN_PLAUSIBLE_NAWM_CBV:
        failures.append(f"NAWM mean CBV unrealistically low ({cbv_nawm_stats['raw_mean']:.4f}).")
    if cbv_nawm_stats["positive_fraction"] < MIN_NAWM_POSITIVE_FRACTION:
        failures.append(f"Too many non-positive NAWM CBV voxels ({cbv_nawm_stats['positive_fraction']:.3f}).")

    finite = rcbv_map[np.isfinite(rcbv_map)]
    max_rcbv = float(np.percentile(finite, 99.9)) if finite.size else 0.0
    nawm_rcbv = rcbv_map[nawm_mask]
    mean_nawm_rcbv = float(np.mean(nawm_rcbv)) if nawm_rcbv.size else 0.0
    if max_rcbv > MAX_PLAUSIBLE_RCBV:
        failures.append(f"99.9th percentile rCBV implausibly high ({max_rcbv:.2f}).")
    if not (0.0 < mean_nawm_rcbv <= MAX_PLAUSIBLE_MEAN_RCBV):
        failures.append(f"NAWM rCBV mean out of range ({mean_nawm_rcbv:.3f}).")
    return failures


def run(args: argparse.Namespace) -> dict:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.out_aif_json.parent.mkdir(parents=True, exist_ok=True)

    img = nib.load(str(args.dsc_4d))
    data = img.get_fdata(dtype=np.float32)
    if data.ndim != 4:
        raise ValueError(f"Expected 4D DSC series, got shape {data.shape}")
    brain_mask = load_bool_mask(args.brain_mask, data.shape[:3])
    nawm_mask = load_bool_mask(args.nawm_mask, data.shape[:3]) & brain_mask
    if not np.any(nawm_mask):
        raise ValueError("NAWM mask is empty; cannot normalise rCBV/rCBF")

    baseline_vols, baseline_metrics = adapt_baseline_vols(data, brain_mask, args.baseline_vols)

    log("[DSC 1/6] Signal -> ΔR2*", args.verbose)
    delta_r2_4d, baseline = compute_delta_r2star(data, baseline_vols, args.te_ms)

    log("[DSC 2/6] AIF detection", args.verbose)
    aif_coord, aif, aif_metrics = detect_aif(delta_r2_4d, brain_mask, args.tr_s, baseline_vols)
    bolus_window, bolus_metrics = detect_bolus_window(aif, baseline_vols, args.tr_s)

    log("[DSC 3/6] Boxerman-Weisskoff leakage correction", args.verbose)
    corrected_4d, k2_map, leakage_ref, leakage_metrics = estimate_k2_and_correct(
        delta_r2_4d, nawm_mask, brain_mask, args.tr_s, baseline_vols
    )

    log(f"[DSC 4/6] Block-circulant {args.svd.upper()} deconvolution", args.verbose)
    maps, deconv_metrics = compute_perfusion_maps(
        corrected_4d, aif, brain_mask, args.tr_s, bolus_window, args.svd, args.csvd_threshold, args.oi_threshold
    )

    log("[DSC 5/6] NAWM normalisation", args.verbose)
    maps["rCBV"], nawm_cbv_stats = normalize_by_nawm(maps["CBV"], nawm_mask)
    maps["rCBF"], nawm_cbf_stats = normalize_by_nawm(maps["CBF"], nawm_mask)
    maps["K2"] = k2_map

    log("[DSC 6/6] QC and outputs", args.verbose)
    failures = validate_outputs(aif, aif_metrics, maps["rCBV"], nawm_mask, nawm_cbv_stats, bolus_metrics, baseline_vols)

    for name, volume in maps.items():
        save_like(img, volume, args.out_dir / f"{args.output_prefix}{name}.nii.gz")
    save_like(img, baseline, args.out_dir / f"{args.output_prefix}baseline_mean.nii.gz")
    save_like(img, np.clip(delta_r2_4d, 0.0, None).max(axis=3), args.out_dir / f"{args.output_prefix}deltaR2star_peak.nii.gz")

    payload = {
        "dsc_4d": str(args.dsc_4d),
        "voxel_indices": [int(v) for v in aif_coord],
        "curve": [float(v) for v in aif],
        "leakage_reference_curve": [float(v) for v in leakage_ref],
        "tr_s": float(args.tr_s),
        "te_ms": float(args.te_ms),
        "baseline_vols": int(baseline_vols),
        "baseline_metrics": baseline_metrics,
        "bolus_window": bolus_metrics,
        "aif_metrics": aif_metrics,
        "leakage_metrics": leakage_metrics,
        "deconvolution_metrics": deconv_metrics,
        "nawm_cbv_stats": nawm_cbv_stats,
        "nawm_cbf_stats": nawm_cbf_stats,
        "fatal_qc_failures": failures,
        "units_note": "CBV/CBF/MTT are relative (uncalibrated); Tmax/TTP in seconds; rCBV/rCBF normalised to NAWM.",
    }
    args.out_aif_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if failures:
        raise ValueError("DSC quantification failed QC: " + " | ".join(failures))
    log(f"Saved DSC maps to {args.out_dir}", args.verbose)
    return payload


def main(argv=None) -> int:
    run(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
