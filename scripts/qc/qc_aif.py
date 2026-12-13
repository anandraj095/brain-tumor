#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AIF QC summary")
    parser.add_argument("--aif-json", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    return parser.parse_args()


def compute_fwhm(curve: np.ndarray, tr_s: float) -> float:
    peak = float(np.max(curve))
    if peak <= 0:
        return 0.0
    above = np.flatnonzero(curve >= peak / 2.0)
    if above.size == 0:
        return 0.0
    return float((above[-1] - above[0] + 1) * tr_s)


def main() -> int:
    args = parse_args()
    payload = json.loads(args.aif_json.read_text(encoding="utf-8"))
    curve = np.asarray(payload.get("curve", []), dtype=np.float32)
    tr_s = float(payload.get("tr_s", 1.0))
    baseline_vols = int(payload.get("baseline_vols", 8))
    peak = float(np.max(curve)) if curve.size else 0.0
    ttp = int(np.argmax(curve)) if curve.size else 0
    fwhm_s = compute_fwhm(curve, tr_s)
    onset_candidates = np.flatnonzero(curve >= 0.1 * peak) if peak > 0 else np.array([], dtype=int)
    onset = int(onset_candidates[0]) if onset_candidates.size else None
    above_5pct = np.flatnonzero(curve >= 0.05 * peak) if peak > 0 else np.array([], dtype=int)
    post_peak_support = int(np.sum(curve[ttp + 1 :] >= 0.05 * peak)) if peak > 0 and ttp + 1 < curve.size else 0
    earliest_valid_peak = max(2, baseline_vols // 2)

    peak_too_early = bool(ttp < earliest_valid_peak)
    mostly_zeros_after_peak = bool(post_peak_support < 3)
    too_spiky = bool(above_5pct.size < 4)
    failures = []
    if peak <= 0.0:
        failures.append("non_positive_peak")
    if peak_too_early:
        failures.append("peak_too_early")
    if mostly_zeros_after_peak:
        failures.append("mostly_zero_after_peak")
    if too_spiky:
        failures.append("too_spiky")
    if not (0.5 <= fwhm_s <= 12.0):
        failures.append("invalid_width")

    qc = {
        "aif_json": str(args.aif_json),
        "peak": peak,
        "time_to_peak_index": ttp,
        "fwhm_seconds": fwhm_s,
        "onset_index": onset,
        "earliest_valid_peak_index": int(earliest_valid_peak),
        "support_frames_above_5pct_peak": int(above_5pct.size),
        "post_peak_support_frames_above_5pct_peak": int(post_peak_support),
        "peak_too_early": peak_too_early,
        "mostly_zeros_after_peak": mostly_zeros_after_peak,
        "too_spiky": too_spiky,
        "passes_basic_peak_check": bool(peak > 0.05),
        "passes_basic_width_check": bool(0.5 <= fwhm_s <= 12.0),
        "passes_qc": len(failures) == 0,
        "qc_failures": failures,
        "voxel_indices": payload.get("voxel_indices", []),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(qc, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
