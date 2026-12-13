#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np


EPS = 1e-6
MIN_PLAUSIBLE_NAWM_CBV = 0.1
MIN_NAWM_POSITIVE_FRACTION = 0.5
MAX_PLAUSIBLE_RCBV = 15.0
MAX_PLAUSIBLE_MEAN_RCBV = 5.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Perfusion sanity checks")
    parser.add_argument("--cbv", type=Path, required=True)
    parser.add_argument("--nawm-mask", type=Path, required=True)
    parser.add_argument("--gm-mask", type=Path, required=True)
    parser.add_argument("--wm-mask", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    return parser.parse_args()


def _load(path: Path) -> np.ndarray:
    return nib.load(str(path)).get_fdata(dtype=np.float32)


def _as_mask(data: np.ndarray) -> np.ndarray:
    return data > 0.5


def _robust_reference(values: np.ndarray) -> dict:
    finite = values[np.isfinite(values)]
    positive = finite[finite > EPS]
    if finite.size == 0:
        return {
            "raw_mean": 0.0,
            "raw_median": 0.0,
            "trimmed_median": 0.0,
            "positive_fraction": 0.0,
        }
    if positive.size == 0:
        return {
            "raw_mean": float(np.mean(finite)),
            "raw_median": float(np.median(finite)),
            "trimmed_median": 0.0,
            "positive_fraction": 0.0,
        }
    lo, hi = np.percentile(positive, [10, 90])
    trimmed = positive[(positive >= lo) & (positive <= hi)]
    trimmed = trimmed if trimmed.size >= 10 else positive
    return {
        "raw_mean": float(np.mean(finite)),
        "raw_median": float(np.median(finite)),
        # Same normalisation as dsc_quantify.py: 10-90 percentile trimmed mean.
        "trimmed_median": float(np.mean(trimmed)),
        "positive_fraction": float(positive.size / max(finite.size, 1)),
    }


def main() -> int:
    args = parse_args()
    cbv = _load(args.cbv)
    nawm = _as_mask(_load(args.nawm_mask))
    gm = _as_mask(_load(args.gm_mask))
    wm = _as_mask(_load(args.wm_mask))

    if not (cbv.shape == nawm.shape == gm.shape == wm.shape):
        raise ValueError(
            f"Shape mismatch: cbv={cbv.shape}, nawm={nawm.shape}, gm={gm.shape}, wm={wm.shape}"
        )

    nawm_values = cbv[nawm]
    gm_values = cbv[gm]
    wm_values = cbv[wm]
    nawm_stats = _robust_reference(nawm_values)
    gm_mean_cbv = float(np.mean(gm_values[np.isfinite(gm_values)])) if np.any(gm) else 0.0
    wm_mean_cbv = float(np.mean(wm_values[np.isfinite(wm_values)])) if np.any(wm) else 0.0
    norm_scale = max(nawm_stats["trimmed_median"], EPS)
    rcbv = cbv / norm_scale if norm_scale > 0 else np.zeros_like(cbv)

    max_rcbv = float(np.percentile(rcbv[np.isfinite(rcbv)], 99.9)) if np.any(np.isfinite(rcbv)) else 0.0
    mean_nawm_rcbv = float(np.mean(rcbv[nawm])) if np.any(nawm) else 0.0
    mean_gm_rcbv = float(np.mean(rcbv[gm])) if np.any(gm) else 0.0
    mean_wm_rcbv = float(np.mean(rcbv[wm])) if np.any(wm) else 0.0

    failures = []
    if nawm_stats["raw_mean"] < MIN_PLAUSIBLE_NAWM_CBV:
        failures.append("nawm_mean_cbv_too_low")
    if nawm_stats["positive_fraction"] < MIN_NAWM_POSITIVE_FRACTION:
        failures.append("nawm_positive_fraction_too_low")
    gm_wm_ratio = float(gm_mean_cbv / max(wm_mean_cbv, EPS)) if wm_mean_cbv > 0 else None
    if gm_wm_ratio is None or not (1.05 <= gm_wm_ratio <= 2.5):
        failures.append("gm_wm_ratio_out_of_range")
    if max_rcbv > MAX_PLAUSIBLE_RCBV:
        failures.append("max_rcbv_too_high")
    if mean_nawm_rcbv > MAX_PLAUSIBLE_MEAN_RCBV:
        failures.append("mean_nawm_rcbv_too_high")

    payload = {
        "cbv_map": str(args.cbv),
        "nawm_mean_cbv": nawm_stats["raw_mean"],
        "nawm_median_cbv": nawm_stats["raw_median"],
        "nawm_trimmed_median_cbv": nawm_stats["trimmed_median"],
        "nawm_positive_fraction": nawm_stats["positive_fraction"],
        "nawm_mean_rcbv": mean_nawm_rcbv,
        "gm_mean_cbv": gm_mean_cbv,
        "wm_mean_cbv": wm_mean_cbv,
        "gm_mean_rcbv": mean_gm_rcbv,
        "wm_mean_rcbv": mean_wm_rcbv,
        "gm_wm_cbv_ratio": gm_wm_ratio,
        "max_rcbv": max_rcbv,
        "passes_nawm_rcbv_check": bool(0.85 <= mean_nawm_rcbv <= 1.15) if np.any(nawm) else False,
        "passes_gm_wm_ratio_check": bool(gm_wm_ratio is not None and 1.05 <= gm_wm_ratio <= 2.5),
        "passes_nawm_cbv_floor_check": bool(nawm_stats["raw_mean"] >= MIN_PLAUSIBLE_NAWM_CBV),
        "passes_rcbv_range_check": bool(max_rcbv <= MAX_PLAUSIBLE_RCBV),
        "passes_qc": len(failures) == 0,
        "qc_failures": failures,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
