# foxa2_3.py
# FOXA2 nuclear signal quantification + (optional) FOXA2 mask previews
# Updated: supports strict 3D DAPI-gating to exclude FOXA2 signal outside nuclei.

import numpy as np
import cv2
from typing import Optional, Dict, Tuple, Any
from pathlib import Path

import pandas as pd
import tifffile as tiff
import imageio.v2 as iio

from scipy.ndimage import gaussian_filter, binary_fill_holes

from skimage.morphology import (
    remove_small_objects,
    white_tophat,
    disk,
    binary_opening,
    binary_closing,
)
from skimage.segmentation import clear_border, find_boundaries
from skimage.filters import (
    threshold_otsu,
    threshold_yen,
    threshold_triangle,
    threshold_li,
    threshold_isodata,
)


# -------------------------------------------------------------------------
# Defaults
# -------------------------------------------------------------------------

FOXA2_MASK_PARAMS: Dict[str, Any] = {
    # intensity normalisation (per slice)
    "norm_lo_pct": 1.0,
    "norm_hi_pct": 99.0,

    # preprocessing
    "smooth_sigma": 0.8,   # small denoise; try 0.5–1.2
    "bg_sigma": 10.0,      # background subtraction blur; try 6–20; set 0 to disable

    # optional tophat
    "use_tophat": False,
    "tophat_r": 2,

    # thresholding
    # methods: "otsu", "yen", "triangle", "li", "isodata", "pct"
    "threshold_method": "otsu",
    "thr_scale": 1.05,     # >1 = stricter (less), <1 = looser (more)
    "guide_pct": 95.0,     # only used if threshold_method == "pct"

    # cleanup
    "min_size": 60,
    "open_r": 1,
    "close_r": 2,
    "fill_holes": True,

    # border
    "clear_border": False,
}


# -------------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------------

def to_u8(a: np.ndarray) -> np.ndarray:
    """Normalize arbitrary array to uint8 (0-255)."""
    a = np.asarray(a)
    if a.size == 0:
        return np.zeros(a.shape, dtype=np.uint8)
    out = cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX)
    return out.astype(np.uint8)


def _safe_percentiles(vals: np.ndarray, lo_pct: float, hi_pct: float) -> Tuple[float, float]:
    vals = np.asarray(vals, dtype=np.float32)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.0, 1.0
    lo = float(np.percentile(vals, lo_pct))
    hi = float(np.percentile(vals, hi_pct))
    if not np.isfinite(lo):
        lo = 0.0
    if not np.isfinite(hi):
        hi = lo + 1.0
    if hi <= lo:
        hi = lo + 1e-6
    return lo, hi


def _norm01(slice2d: np.ndarray, lo_pct: float, hi_pct: float, roi_mask: Optional[np.ndarray]) -> np.ndarray:
    """Percentile-normalize to [0,1]. If roi_mask given, percentiles are computed within ROI."""
    f = slice2d.astype(np.float32, copy=False)
    if roi_mask is not None and np.any(roi_mask):
        lo, hi = _safe_percentiles(f[roi_mask], lo_pct, hi_pct)
    else:
        lo, hi = _safe_percentiles(f, lo_pct, hi_pct)
    out = (f - lo) / (hi - lo)
    return np.clip(out, 0.0, 1.0)


def _preprocess_slice(
    slice2d: np.ndarray,
    params: Dict[str, Any],
    roi_mask: Optional[np.ndarray],
) -> np.ndarray:
    """
    Returns float32 [0,1] processed slice.
    Steps: optional smoothing -> optional background subtraction -> percentile norm.
    """
    f = slice2d.astype(np.float32, copy=False)

    smooth_sigma = float(params.get("smooth_sigma", 0.0) or 0.0)
    if smooth_sigma > 0:
        f = gaussian_filter(f, sigma=smooth_sigma)

    bg_sigma = float(params.get("bg_sigma", 0.0) or 0.0)
    if bg_sigma > 0:
        bg = gaussian_filter(f, sigma=bg_sigma)
        f = f - bg
        f[f < 0] = 0.0

    f01 = _norm01(
        f,
        lo_pct=float(params.get("norm_lo_pct", 1.0)),
        hi_pct=float(params.get("norm_hi_pct", 99.0)),
        roi_mask=roi_mask,
    )

    if bool(params.get("use_tophat", False)):
        r = int(params.get("tophat_r", 2))
        r = max(1, r)
        f01 = white_tophat(f01, disk(r))
        f01 = _norm01(f01, 0.0, 99.9, roi_mask=roi_mask)

    return f01.astype(np.float32, copy=False)


def _threshold_value(
    f01: np.ndarray,
    method: str,
    guide_pct: float,
    roi_mask: Optional[np.ndarray],
) -> float:
    """Compute threshold on f01 within ROI if available."""
    method = (method or "otsu").lower().strip()
    if roi_mask is not None and np.any(roi_mask):
        vals = f01[roi_mask]
    else:
        vals = f01.ravel()

    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 1.0

    v = vals[vals > 0]
    vals_use = v if v.size > 50 else vals

    try:
        if method == "pct":
            return float(np.percentile(vals_use, guide_pct))
        if method == "yen":
            return float(threshold_yen(vals_use))
        if method == "triangle":
            return float(threshold_triangle(vals_use))
        if method == "li":
            return float(threshold_li(vals_use))
        if method == "isodata":
            return float(threshold_isodata(vals_use))
        return float(threshold_otsu(vals_use))  # default
    except Exception:
        return float(np.percentile(vals_use, guide_pct))


def _cleanup_mask(mask: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    """2D cleanup for a boolean mask."""
    out = mask.astype(bool, copy=False)

    min_size = int(params.get("min_size", 1))
    if min_size > 1:
        out = remove_small_objects(out, min_size=min_size)

    open_r = int(params.get("open_r", 0) or 0)
    if open_r > 0:
        out = binary_opening(out, disk(open_r))

    close_r = int(params.get("close_r", 0) or 0)
    if close_r > 0:
        out = binary_closing(out, disk(close_r))

    if bool(params.get("fill_holes", True)):
        out = binary_fill_holes(out)

    if bool(params.get("clear_border", False)):
        out = clear_border(out)

    return out.astype(bool, copy=False)


def _as_bool_zyx_from_labels(nuc_labels_zyx: np.ndarray) -> np.ndarray:
    """Convert nuclei label volume (ZYX) to boolean mask (ZYX)."""
    if nuc_labels_zyx is None:
        raise ValueError("nuc_labels_zyx is None")
    if nuc_labels_zyx.ndim != 3:
        raise ValueError(f"nuc_labels_zyx must be 3D (ZYX), got shape={nuc_labels_zyx.shape}")
    return (nuc_labels_zyx > 0)


# -------------------------------------------------------------------------
# 1) 3D FOXA2 mask (slice-wise) with optional strict 3D DAPI gating
# -------------------------------------------------------------------------

def mask3d_slicewise(
    stack_zyx: np.ndarray,
    params: dict,
    constrain_2d: Optional[np.ndarray] = None,
    constrain_zyx: Optional[np.ndarray] = None,
    nuc_labels_zyx: Optional[np.ndarray] = None,
    debug_dirs: Optional[Dict[str, Path]] = None,
    img_name: Optional[str] = None,
    proj_label: str = "MIP",
) -> np.ndarray:
    """
    Build a 3D FOXA2 mask slice-by-slice from a (Z,Y,X) stack.

    Goal: if you pass DAPI nuclei labels, FOXA2 detection is restricted to nuclei volume.

    Priority for ROI gating:
      1) nuc_labels_zyx  -> ROI = (nuc_labels_zyx[z] > 0)  [STRICT 3D gate]
      2) constrain_zyx   -> ROI = constrain_zyx[z]          [STRICT 3D gate]
      3) constrain_2d    -> ROI = constrain_2d              [2D gate, same for all Z]
      4) None            -> no gating

    Notes:
    - Threshold is computed *within ROI* if provided (reduces background-driven thresholds).
    - ROI is applied both before and after cleanup to prevent morphology leaking outside.
    """
    if stack_zyx.ndim != 3:
        raise ValueError(f"stack_zyx must be 3D (Z,Y,X), got shape={stack_zyx.shape}")

    Z, Y, X = stack_zyx.shape
    out = np.zeros((Z, Y, X), dtype=bool)

    method = params.get("threshold_method", "otsu")
    guide_pct = float(params.get("guide_pct", 95.0))
    thr_scale = float(params.get("thr_scale", 1.0))

    # Build ROI sources
    roi2d = constrain_2d.astype(bool) if constrain_2d is not None else None

    if nuc_labels_zyx is not None:
        roi3d = _as_bool_zyx_from_labels(nuc_labels_zyx)
    elif constrain_zyx is not None:
        if constrain_zyx.shape != stack_zyx.shape:
            raise ValueError(
                f"constrain_zyx must match stack_zyx shape {stack_zyx.shape}, got {constrain_zyx.shape}"
            )
        roi3d = constrain_zyx.astype(bool)
    else:
        roi3d = None

    save_debug = debug_dirs is not None and img_name is not None
    if save_debug:
        raw3d_u8 = np.zeros((Z, Y, X), dtype=np.uint8)
        proc3d_u8 = np.zeros((Z, Y, X), dtype=np.uint8)
        thr_init3d = np.zeros((Z, Y, X), dtype=np.uint8)
        thr_final3d = np.zeros((Z, Y, X), dtype=np.uint8)

    for z in range(Z):
        raw = stack_zyx[z]
        if save_debug:
            raw3d_u8[z] = to_u8(raw)

        # slice-specific ROI (STRICT 3D) if available, else 2D ROI, else None
        roi_mask = roi3d[z] if roi3d is not None else roi2d

        # If ROI exists but empty on this slice, keep mask empty (no nucleus here)
        if roi_mask is not None and not np.any(roi_mask):
            continue

        f01 = _preprocess_slice(raw, params=params, roi_mask=roi_mask)

        if save_debug:
            proc3d_u8[z] = (np.clip(f01, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

        thr_val = _threshold_value(f01, method=method, guide_pct=guide_pct, roi_mask=roi_mask)
        thr_val = float(np.clip(thr_val * thr_scale, 0.0, 1.0))

        thr = f01 >= thr_val

        # hard gate to ROI before cleanup
        if roi_mask is not None:
            thr &= roi_mask

        if save_debug:
            thr_init3d[z] = (thr.astype(np.uint8) * 255)

        thr = _cleanup_mask(thr, params=params)

        # hard gate again after cleanup (prevents leakage)
        if roi_mask is not None:
            thr &= roi_mask

        out[z] = thr

        if save_debug:
            thr_final3d[z] = (thr.astype(np.uint8) * 255)

    if save_debug:
        raw_dir = debug_dirs["raw"]
        top_dir = debug_dirs["tophat"]      # used as processed folder in your scheme
        thr_dir = debug_dirs["threshold"]
        mask_dir = debug_dirs["mask"]

        raw_dir.mkdir(parents=True, exist_ok=True)
        top_dir.mkdir(parents=True, exist_ok=True)
        thr_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        tiff.imwrite(raw_dir / f"{img_name}_{proj_label}_FOXA2_raw3D_u8.tif", raw3d_u8, imagej=True)
        tiff.imwrite(top_dir / f"{img_name}_{proj_label}_FOXA2_proc3D_u8.tif", proc3d_u8, imagej=True)
        tiff.imwrite(thr_dir / f"{img_name}_{proj_label}_FOXA2_threshInit3D.tif", thr_init3d, imagej=True)
        tiff.imwrite(mask_dir / f"{img_name}_{proj_label}_FOXA2_mask3D.tif", thr_final3d, imagej=True)

        mip_raw = raw3d_u8.max(axis=0)
        mip_proc = proc3d_u8.max(axis=0)
        mip_thr = thr_init3d.max(axis=0)
        mip_mask = thr_final3d.max(axis=0)

        iio.imwrite(raw_dir / f"{img_name}_{proj_label}_FOXA2_raw3D_MIP.png", mip_raw)
        iio.imwrite(top_dir / f"{img_name}_{proj_label}_FOXA2_proc3D_MIP.png", mip_proc)
        iio.imwrite(thr_dir / f"{img_name}_{proj_label}_FOXA2_threshInit3D_MIP.png", mip_thr)
        iio.imwrite(mask_dir / f"{img_name}_{proj_label}_FOXA2_mask3D_MIP.png", mip_mask)

    return out


# -------------------------------------------------------------------------
# 2) FOXA2 overlays (2D)
# -------------------------------------------------------------------------

def foxa2_overlay(
    u8_foxa2: np.ndarray,
    nuc_lab: np.ndarray,
    color=(0, 255, 0),
    thick: int = 2,
) -> np.ndarray:
    """Overlay nucleus boundaries on a FOXA2 2D image (uint8)."""
    rgb = np.dstack([u8_foxa2] * 3)
    bnd = find_boundaries(nuc_lab, mode="outer")
    if thick > 1:
        bnd = cv2.dilate(
            bnd.astype(np.uint8),
            np.ones((thick, thick), np.uint8),
            iterations=1,
        ).astype(bool)
    rgb[bnd] = color
    return rgb


# -------------------------------------------------------------------------
# 3) Per-nucleus FOXA2 3D metrics (already DAPI-gated by design)
# -------------------------------------------------------------------------

def foxa2_3d_metrics(
    nuc_labels_zyx: np.ndarray,
    foxa2_zyx: np.ndarray,
    px_um: float,
    z_um: float,
    save_preview_to: Optional[Path] = None,
    base_name: str = "",
    preview_mode: str = "max",
    norm_percentile: float = 99.0,
    min_rel_intensity: float = 0.15,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Compute 3D FOXA2 metrics per nucleus.

    Important:
    - Metrics are computed ONLY inside nuc_labels_zyx > 0 (so non-DAPI-correlated FOXA2
      is already excluded from the quantification).
    """
    foxa2 = foxa2_zyx.astype(np.float32, copy=False)

    in_nuc = nuc_labels_zyx > 0
    vals = foxa2[in_nuc]
    vals = vals[np.isfinite(vals)]
    vals = vals[vals > 0]

    if vals.size > 0:
        p = float(np.percentile(vals, norm_percentile))
        if p <= 0:
            p = float(vals.max())
    else:
        p = 1.0
    if p <= 0:
        p = 1.0

    foxa2_norm = np.clip(foxa2 / p, 0.0, 1.0)

    labels_1d = nuc_labels_zyx.ravel()
    inten_1d = foxa2_norm.ravel()
    valid = labels_1d > 0

    if not np.any(valid):
        df = pd.DataFrame(
            {
                "label": [],
                "nucleus_voxels": [],
                "FOXA2_mean_intensity_3D": [],
                "FOXA2_max_intensity_3D": [],
                "FOXA2_int_sum_3D": [],
                "FOXA2_bright_voxels_3D": [],
                "FOXA2_bright_fraction_3D": [],
            }
        )
        summary = {
            "n_total_nuclei": 0,
            "norm_percentile": float(norm_percentile),
            "norm_value": float(p),
            "min_rel_intensity": float(min_rel_intensity),
        }
    else:
        lab = labels_1d[valid].astype(np.int32, copy=False)
        inten = inten_1d[valid].astype(np.float32, copy=False)
        max_label = int(lab.max())

        voxel_counts = np.bincount(lab, minlength=max_label + 1)
        sum_inten = np.bincount(lab, weights=inten, minlength=max_label + 1)

        max_inten = np.zeros(max_label + 1, dtype=np.float32)
        np.maximum.at(max_inten, lab, inten)

        bright = inten >= float(min_rel_intensity)
        bright_counts = np.bincount(lab, weights=bright.astype(np.int32), minlength=max_label + 1)

        labels = np.nonzero(voxel_counts)[0]
        labels = labels[labels > 0]

        nuc_vox = voxel_counts[labels]

        mean_inten = np.zeros_like(nuc_vox, dtype=np.float32)
        nonzero = nuc_vox > 0
        mean_inten[nonzero] = sum_inten[labels][nonzero] / nuc_vox[nonzero]

        df = pd.DataFrame(
            {
                "label": labels.astype(np.int32),
                "nucleus_voxels": nuc_vox.astype(int),
                "FOXA2_mean_intensity_3D": mean_inten,
                "FOXA2_max_intensity_3D": max_inten[labels],
                "FOXA2_int_sum_3D": sum_inten[labels],
                "FOXA2_bright_voxels_3D": bright_counts[labels].astype(int),
            }
        )

        df["FOXA2_bright_fraction_3D"] = np.where(
            df["nucleus_voxels"] > 0,
            df["FOXA2_bright_voxels_3D"] / df["nucleus_voxels"],
            0.0,
        )

        summary = {
            "n_total_nuclei": int(df.shape[0]),
            "norm_percentile": float(norm_percentile),
            "norm_value": float(p),
            "min_rel_intensity": float(min_rel_intensity),
        }

    # ---------- overlay preview ----------
    if save_preview_to is not None:
        save_preview_to.mkdir(parents=True, exist_ok=True)

        if preview_mode.lower() == "max":
            foxa2_mip = foxa2_zyx.max(axis=0)
        elif preview_mode.lower() == "mean":
            foxa2_mip = foxa2_zyx.mean(axis=0)
        elif preview_mode.lower() == "median":
            foxa2_mip = np.median(foxa2_zyx, axis=0)
        else:
            foxa2_mip = foxa2_zyx.max(axis=0)

        lo, hi = np.percentile(foxa2_mip, [1, 99])
        if hi <= lo:
            hi = lo + 1.0
        foxa2_norm2d = np.clip((foxa2_mip - lo) / (hi - lo), 0.0, 1.0)
        u8_foxa2 = (foxa2_norm2d * 255.0 + 0.5).astype(np.uint8)

        labels_2d = nuc_labels_zyx.max(axis=0)
        ov = foxa2_overlay(u8_foxa2, labels_2d, color=(0, 255, 0), thick=2)

        iio.imwrite(save_preview_to / f"{base_name}_FOXA2_3D_overlay.png", ov.astype(np.uint8))

    return df, summary
