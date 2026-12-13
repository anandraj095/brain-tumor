"""Contralateral-hemisphere selection for the NAWM reference region.

rCBV/rCBF are normalised to normal-appearing white matter (NAWM) in the
hemisphere *opposite* the tumour. Two details matter:

* Left/right must be defined in scanner world coordinates (RAS, via the NIfTI
  affine), not by voxel index: voxel ordering depends on the acquisition and
  a voxel-index split silently swaps hemispheres for LAS-stored images.
* The tumour side is taken from ``--tumor-side`` when given; otherwise it is
  inferred from the hemispheric asymmetry of hyper-intense (enhancing) voxels
  on the skull-stripped T1c.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from ..common.helpers import PipelineError

EPS = 1e-6
MIN_BRAIN_VOXELS = 1000
# Automatic side decision requires the dominant hemisphere to have at least
# MIN_ASYMMETRY_RATIO times the enhancement fraction of the other one, and an
# absolute difference of MIN_ASYMMETRY_DELTA (0.2 % of hemisphere voxels,
# i.e. ~1.5 ml for a 700 ml hemisphere) so that noise cannot trigger it.
MIN_ASYMMETRY_RATIO = 2.0
MIN_ASYMMETRY_DELTA = 0.002


@dataclass(frozen=True)
class HemisphereSelection:
    tumor_side: Optional[str]
    contralateral_side: str
    selected_by: str
    midline_x_mm: float
    metrics: Dict[str, float] = field(default_factory=dict)
    warnings: tuple = ()


def world_x(affine: np.ndarray, shape) -> np.ndarray:
    """Return the RAS world x-coordinate (mm) of every voxel centre."""
    i = np.arange(shape[0], dtype=np.float32)[:, None, None]
    j = np.arange(shape[1], dtype=np.float32)[None, :, None]
    k = np.arange(shape[2], dtype=np.float32)[None, None, :]
    return (affine[0, 0] * i + affine[0, 1] * j + affine[0, 2] * k + affine[0, 3]).astype(np.float32)


def hemisphere_masks(brain_mask: np.ndarray, affine: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Split a brain mask at its median world-x position. Returns (left, right, midline_mm)."""
    if int(np.count_nonzero(brain_mask)) < MIN_BRAIN_VOXELS:
        raise PipelineError("Brain mask too small to estimate the midline reliably")
    x = world_x(affine, brain_mask.shape)
    midline = float(np.median(x[brain_mask]))
    # RAS convention: +x points to the subject's right.
    left = brain_mask & (x < midline)
    right = brain_mask & (x >= midline)
    return left, right, midline


def enhancement_score(t1c: np.ndarray, roi: np.ndarray, brain: np.ndarray) -> float:
    """Fraction of ROI voxels that are robust outliers (z > 3.5) relative to the whole brain."""
    values = t1c[brain]
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    z = (t1c[roi] - median) / max(1.4826 * mad, EPS)
    return float(np.mean(z > 3.5)) if z.size else 0.0


def select_contralateral(
    t1c_brain: np.ndarray,
    brain_mask: np.ndarray,
    affine: np.ndarray,
    tumor_side: str = "auto",
) -> tuple[HemisphereSelection, np.ndarray]:
    """Decide the contralateral hemisphere and return (selection, contralateral_mask)."""
    left, right, midline = hemisphere_masks(brain_mask, affine)
    side = (tumor_side or "auto").strip().lower()
    warnings = []

    left_score = enhancement_score(t1c_brain, left, brain_mask)
    right_score = enhancement_score(t1c_brain, right, brain_mask)
    metrics = {"left_enhancement_score": left_score, "right_enhancement_score": right_score}

    if side in ("left", "right"):
        selected_by = "user"
        detected = side
    elif side == "auto":
        selected_by = "t1c_asymmetry"
        high, low = max(left_score, right_score), min(left_score, right_score)
        metrics["asymmetry_ratio"] = high / max(low, EPS)
        if high - low < MIN_ASYMMETRY_DELTA or high < MIN_ASYMMETRY_RATIO * low:
            warnings.append(
                "T1c enhancement asymmetry too weak to localise the tumour; defaulting to the left "
                "hemisphere as reference. Pass --tumor-side to override."
            )
            detected = None
        else:
            detected = "left" if left_score > right_score else "right"
    else:
        raise PipelineError(f"Unsupported tumour side '{tumor_side}'. Use left, right or auto.")

    contralateral = "left" if detected in (None, "right") else "right"
    selection = HemisphereSelection(
        tumor_side=detected,
        contralateral_side=contralateral,
        selected_by=selected_by,
        midline_x_mm=midline,
        metrics=metrics,
        warnings=tuple(warnings),
    )
    return selection, (left if contralateral == "left" else right)
