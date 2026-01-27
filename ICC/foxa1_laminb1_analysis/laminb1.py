# ------------------------------------------------------------
# LaminB1 "loss" quantification that is robust to partial rims.
#
# Why this version:
# - Your stacks/resolution often do NOT show a complete rim -> coverage-based rules
#   will misclassify thick-but-partial rims as "loss" and thin-but-complete rims as "healthy".
# - Instead we measure LaminB1 specifically in a perinuclear ANNULUS and classify using:
#     (1) per-nucleus, local background-normalized rim intensity (z-score)
#     (2) rim thickness inside the annulus (in µm), independent of completeness
#
# Output:
# - per-nucleus CSV with continuous metrics + optional 2-class label (healthy/loss)
# - summary CSV + overlay images (signal mask + boundaries)
#
# Notes:
# - "LAMINB1_is_positive" is defined as HEALTHY (i.e., NOT loss), consistent with your plots.
# - Intermediate class is NOT used.
# ------------------------------------------------------------

from __future__ import annotations

import numpy as np
import cv2
from typing import Optional, Dict, Tuple, Any
from pathlib import Path

import pandas as pd
import tifffile as tiff
import imageio.v2 as iio

import scipy.ndimage as ndi
from scipy.ndimage import distance_transform_edt
from skimage.segmentation import find_boundaries


# ---------------------------
# Small helpers
# ---------------------------

def make_mip_uint8(stack_zyx: np.ndarray, clip_p: Tuple[float, float] = (1.0, 99.8)) -> np.ndarray:
    """MIP + robust contrast to uint8 for saving previews."""
    if stack_zyx.ndim != 3:
        raise ValueError(f"make_mip_uint8 expects (Z,Y,X), got {stack_zyx.shape}")
    mip = stack_zyx.max(axis=0).astype(np.float32)
    lo, hi = np.percentile(mip, clip_p)
    if not np.isfinite(lo):
        lo = 0.0
    if not np.isfinite(hi) or hi <= lo:
        hi = lo + 1.0
    mip = np.clip((mip - lo) / (hi - lo), 0.0, 1.0)
    return (mip * 255.0 + 0.5).astype(np.uint8)


def save_raw_slice(stack_zyx: np.ndarray, out_dir: Path, img_name: str, channel_name: str = "LAMINB1") -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mid = stack_zyx.shape[0] // 2
    tiff.imwrite(
        out_dir / f"{img_name}_{channel_name}_true_raw_midZ.tif",
        stack_zyx[mid].astype(np.uint16, copy=False),
        imagej=True,
    )


def merge_dapi_lamin_mask_png(
    dapi_mip_u8: np.ndarray,
    lamin_mip_u8: np.ndarray,
    mask_bool: Optional[np.ndarray] = None
) -> np.ndarray:
    """RGB merge: DAPI->blue, Lamin->green, optional mask->red."""
    rgb = np.zeros((dapi_mip_u8.shape[0], dapi_mip_u8.shape[1], 3), dtype=np.uint8)
    rgb[..., 2] = dapi_mip_u8
    rgb[..., 1] = lamin_mip_u8
    if mask_bool is not None:
        rgb[mask_bool.astype(bool), 0] = 255
    return rgb


def overlay_boundaries(
    base_u8: np.ndarray,
    labels_2d: np.ndarray,
    chosen_labels: np.ndarray,
    color_bgr=(0, 255, 0),
    thick: int = 1,
) -> np.ndarray:
    """Overlay boundaries for a subset of nuclei labels."""
    if base_u8.ndim == 2:
        rgb = cv2.cvtColor(base_u8, cv2.COLOR_GRAY2BGR)
    else:
        rgb = base_u8.copy()

    chosen = np.unique(np.asarray(chosen_labels, dtype=int))
    chosen = chosen[chosen > 0]
    if chosen.size == 0:
        return rgb

    mask = np.isin(labels_2d, chosen)
    bnd = find_boundaries(mask, mode="outer")
    if thick > 1:
        bnd = cv2.dilate(bnd.astype(np.uint8), np.ones((thick, thick), np.uint8), iterations=1).astype(bool)

    rgb[bnd] = color_bgr
    return rgb


def _robust_median_mad(vals: np.ndarray) -> Tuple[float, float]:
    """Return (median, sigma) where sigma = 1.4826*MAD."""
    vals = np.asarray(vals, dtype=np.float32)
    vals = vals[np.isfinite(vals)]
    if vals.size < 32:
        if vals.size == 0:
            return 0.0, 1.0
        med = float(np.median(vals))
        sig = float(np.std(vals) + 1e-6)
        return med, sig
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    sig = float(1.4826 * mad + 1e-6)
    return med, sig


def _per_label_median_sigma(
    labels: np.ndarray,
    values: np.ndarray,
    minlength: int,
    default_med: float,
    default_sig: float,
    min_count: int = 64,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Robust median + MAD sigma per label.
    Returns (med_per, sig_per, count_per).
    """
    labels = np.asarray(labels, dtype=np.int32)
    values = np.asarray(values, dtype=np.float32)
    ok = (labels > 0) & np.isfinite(values)
    labels = labels[ok]
    values = values[ok]

    med = np.full(minlength, float(default_med), dtype=np.float32)
    sig = np.full(minlength, float(default_sig), dtype=np.float32)
    cnt = np.zeros(minlength, dtype=np.int64)

    if labels.size == 0:
        return med, sig, cnt

    order = np.argsort(labels)
    lab = labels[order]
    val = values[order]

    cuts = np.nonzero(np.diff(lab))[0] + 1
    starts = np.r_[0, cuts]
    ends = np.r_[cuts, lab.size]

    for s, e in zip(starts, ends):
        L = int(lab[s])
        if L <= 0:
            continue
        v = val[s:e]
        cnt[L] = int(v.size)
        if v.size < int(min_count):
            continue
        m, sd = _robust_median_mad(v)
        med[L] = float(m)
        sig[L] = float(sd)

    return med, sig, cnt


def _per_label_quantile(
    labels: np.ndarray,
    values: np.ndarray,
    q: float,
    minlength: int,
    default: float = 0.0,
    min_count: int = 12,
) -> np.ndarray:
    """Quantile per label with a single pass over sorted labels."""
    q = float(np.clip(q, 0.0, 1.0))
    labels = np.asarray(labels, dtype=np.int32)
    values = np.asarray(values, dtype=np.float32)

    ok = (labels > 0) & np.isfinite(values)
    labels = labels[ok]
    values = values[ok]

    out = np.full(minlength, float(default), dtype=np.float32)
    if labels.size == 0:
        return out

    order = np.argsort(labels)
    lab = labels[order]
    val = values[order]

    cuts = np.nonzero(np.diff(lab))[0] + 1
    starts = np.r_[0, cuts]
    ends = np.r_[cuts, lab.size]

    for s, e in zip(starts, ends):
        L = int(lab[s])
        if L <= 0:
            continue
        v = val[s:e]
        if v.size < int(min_count):
            continue
        k = int(np.floor(q * (v.size - 1)))
        out[L] = float(np.partition(v, k)[k])

    return out


def _bincount_sum_count(
    labels_flat: np.ndarray,
    values_flat: np.ndarray,
    mask_flat: np.ndarray,
    minlength: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if not np.any(mask_flat):
        return np.zeros(minlength, np.float64), np.zeros(minlength, np.int64)
    lab = labels_flat[mask_flat].astype(np.int32, copy=False)
    vals = values_flat[mask_flat].astype(np.float32, copy=False)
    sums = np.bincount(lab, weights=vals, minlength=minlength)
    cnts = np.bincount(lab, minlength=minlength)
    return sums, cnts


def _thickness_quantile_um_per_label_roi(
    signal_label_map: np.ndarray,
    px_um: float,
    pad: int = 8,
    q: float = 0.90,
) -> np.ndarray:
    """
    Thickness quantile per label (µm):
    - For each label, crop ROI (bounding box on the label's signal pixels)
    - thickness = 2 * EDT(signal_mask) in µm
    - return quantile q thickness
    """
    signal_label_map = signal_label_map.astype(np.int32, copy=False)
    max_label = int(signal_label_map.max()) if signal_label_map.size else 0
    out = np.zeros(max_label + 1, dtype=np.float32)
    if max_label == 0:
        return out

    objs = ndi.find_objects(signal_label_map)
    for L, slc in enumerate(objs, start=1):
        if slc is None:
            continue
        y0, y1 = slc[0].start, slc[0].stop
        x0, x1 = slc[1].start, slc[1].stop

        y0 = max(0, y0 - pad)
        x0 = max(0, x0 - pad)
        y1 = min(signal_label_map.shape[0], y1 + pad)
        x1 = min(signal_label_map.shape[1], x1 + pad)

        roi = signal_label_map[y0:y1, x0:x1]
        mask = (roi == L)
        if mask.sum() < 12:
            continue

        dt = distance_transform_edt(mask, sampling=(float(px_um), float(px_um))).astype(np.float32)
        thick_um = 2.0 * dt[mask]
        if thick_um.size < 12:
            continue
        k = int(np.floor(float(q) * (thick_um.size - 1)))
        out[L] = float(np.partition(thick_um, k)[k])

    return out


# ---------------------------
# Core metrics (intensity + thickness)
# ---------------------------

def laminb1_metrics_perinuclear_annulus(
    marker_zyx: np.ndarray,
    nuc_labels_zyx: np.ndarray,
    df_nuc3d: pd.DataFrame,
    px_um: float,
    z_um: float,
    signal_projection: str = "max",
    annulus_in_px: int = 2,
    annulus_out_px: int = 2,
    bg_inner_px: int = 6,
    bg_outer_px: int = 20,
    bg_min_count: int = 128,
    z_thr_signal: float = 3.0,
    min_signal_pixels: int = 8,
    signal_fraction_min_healthy: float = 0.12,  
    loss_z_p90_max: float = 2.0,
    loss_thick_p90_max_um: float = 0.20,
    use_unknown_class: bool = True,
    class_strategy: str = "fixed",
    z_p90_min_healthy: float = 4.0,
    z_global_p90_min_healthy: float = 2.0,
    thick_p90_min_um: float = 0.35,
    score_w_z: float = 1.0,
    score_w_thick: float = 2.0,
    thick_scale_um: float = 0.25,
    score_quantile: float = 0.30,
    min_peri_pixels: int = 40,
    thickness_mode: str = "roi_dt",
) -> Tuple[pd.DataFrame, Dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      df_out, summary, peri_label_map, peri_mask, signal_mask, signal_label_map
    """
    if marker_zyx.ndim != 3:
        raise ValueError(f"marker_zyx must be (Z,Y,X), got {marker_zyx.shape}")
    if nuc_labels_zyx.ndim != 3:
        raise ValueError(f"nuc_labels_zyx must be (Z,Y,X), got {nuc_labels_zyx.shape}")

    labels_2d = nuc_labels_zyx[0].astype(np.int32, copy=False)
    nucleus_mask = labels_2d > 0

    max_label = int(labels_2d.max()) if labels_2d.size else 0
    minlength = max_label + 1

    proj = signal_projection.lower().strip()
    if proj == "max":
        lamin_2d = marker_zyx.max(axis=0).astype(np.float32, copy=False)
    elif proj == "mean":
        lamin_2d = marker_zyx.mean(axis=0, dtype=np.float32)
    else:
        raise ValueError("signal_projection must be 'max' or 'mean'")

    dist_inside = distance_transform_edt(nucleus_mask).astype(np.float32)
    dist_outside, inds = distance_transform_edt((~nucleus_mask).astype(np.uint8), return_indices=True)
    dist_outside = dist_outside.astype(np.float32)
    nearest_label = labels_2d[inds[0], inds[1]].astype(np.int32, copy=False)

    ann_in = int(max(0, annulus_in_px))
    ann_out = int(max(0, annulus_out_px))

    inner_band = nucleus_mask & (dist_inside > 0) & (dist_inside <= float(ann_in))
    outer_band = (~nucleus_mask) & (dist_outside > 0) & (dist_outside <= float(ann_out))

    peri_mask = inner_band | outer_band
    peri_label_map = np.zeros_like(labels_2d, dtype=np.int32)
    peri_label_map[inner_band] = labels_2d[inner_band]
    peri_label_map[outer_band] = nearest_label[outer_band]

    bg_in = int(max(1, bg_inner_px))
    bg_out = int(max(bg_in + 1, bg_outer_px))
    bg_ring = (~nucleus_mask) & (dist_outside >= float(bg_in)) & (dist_outside <= float(bg_out))

    bg_vals = lamin_2d[bg_ring]
    global_med, global_sig = _robust_median_mad(bg_vals if bg_vals.size else lamin_2d[~nucleus_mask])
    z_global_map = ((lamin_2d - float(global_med)) / (float(global_sig) + 1e-6)).astype(np.float32, copy=False)

    bg_labels = nearest_label[bg_ring]
    bg_med, bg_sig, _bg_cnt = _per_label_median_sigma(
        labels=bg_labels.ravel(),
        values=bg_vals.ravel(),
        minlength=minlength,
        default_med=float(global_med),
        default_sig=float(global_sig),
        min_count=int(bg_min_count),
    )

    peri_vals = lamin_2d[peri_mask].astype(np.float32, copy=False)
    peri_labs = peri_label_map[peri_mask].astype(np.int32, copy=False)
    sig = bg_sig[peri_labs].astype(np.float32, copy=False)
    med = bg_med[peri_labs].astype(np.float32, copy=False)

    # sigma floor to avoid inflated z when bg is "too clean"
    sig_floor = max(1e-6, 0.5 * float(global_sig))   # tune 0.3–1.0
    sig = np.maximum(sig, sig_floor).astype(np.float32, copy=False)

    z = (peri_vals - med) / (sig + 1e-6)

    signal_mask = np.zeros_like(labels_2d, dtype=bool)
    signal_mask_flat = (z >= float(z_thr_signal)) & (peri_labs > 0)
    idx = np.flatnonzero(peri_mask.ravel())
    signal_mask.ravel()[idx[signal_mask_flat]] = True

    signal_label_map = np.zeros_like(labels_2d, dtype=np.int32)
    signal_label_map[signal_mask] = peri_label_map[signal_mask]

    labels_flat = peri_label_map.ravel()
    vals_flat = lamin_2d.ravel()

    peri_sums, peri_cnts = _bincount_sum_count(labels_flat, vals_flat, peri_mask.ravel(), minlength)
    sig_sums, sig_cnts = _bincount_sum_count(labels_flat, vals_flat, signal_mask.ravel(), minlength)

    peri_mean = np.zeros(minlength, np.float32)
    sig_mean = np.zeros(minlength, np.float32)
    ok_p = peri_cnts > 0
    ok_s = sig_cnts > 0
    peri_mean[ok_p] = (peri_sums[ok_p] / peri_cnts[ok_p]).astype(np.float32)
    sig_mean[ok_s] = (sig_sums[ok_s] / sig_cnts[ok_s]).astype(np.float32)

    sig_frac = np.zeros(minlength, np.float32)
    sig_frac[ok_p] = (sig_cnts[ok_p] / (peri_cnts[ok_p] + 1e-9)).astype(np.float32)

    peri_p90_int = _per_label_quantile(peri_labs, peri_vals, 0.90, minlength, default=0.0, min_count=12)
    peri_p90_z = _per_label_quantile(peri_labs, z.astype(np.float32), 0.90, minlength, default=0.0, min_count=12)
    peri_p90_z_global = _per_label_quantile(
        peri_labs, z_global_map[peri_mask].astype(np.float32), 0.90,
        minlength, default=0.0, min_count=12
    )

    bnd = find_boundaries(labels_2d, mode="outer")
    perim_cnt = np.bincount(labels_2d[bnd].ravel(), minlength=minlength).astype(np.int64)

    thickness_mode = str(thickness_mode).lower().strip()
    if thickness_mode == "roi_dt":
        thick_p90_um = _thickness_quantile_um_per_label_roi(
            signal_label_map=signal_label_map,
            px_um=float(px_um),
            pad=int(max(4, ann_in + ann_out + 6)),
            q=0.90,
        )
        thick_p50_um = _thickness_quantile_um_per_label_roi(
            signal_label_map=signal_label_map,
            px_um=float(px_um),
            pad=int(max(4, ann_in + ann_out + 6)),
            q=0.50,
        )

        if thick_p90_um.shape[0] != minlength:
            tmp = np.zeros(minlength, dtype=np.float32)
            n = min(tmp.size, thick_p90_um.size)
            tmp[:n] = thick_p90_um[:n]
            thick_p90_um = tmp

        if thick_p50_um.shape[0] != minlength:
            tmp = np.zeros(minlength, dtype=np.float32)
            n = min(tmp.size, thick_p50_um.size)
            tmp[:n] = thick_p50_um[:n]
            thick_p50_um = tmp

    elif thickness_mode == "area_over_perimeter":
        thick_p90_um = np.zeros(minlength, dtype=np.float32)
        thick_p50_um = np.zeros(minlength, dtype=np.float32)  # fallback

        ok = (perim_cnt > 0)
        avg_width_px = np.zeros(minlength, dtype=np.float32)
        avg_width_px[ok] = (sig_cnts[ok] / (perim_cnt[ok] + 1e-9)).astype(np.float32)
        thick_p90_um[ok] = avg_width_px[ok] * float(px_um)
        thick_p50_um[ok] = thick_p90_um[ok]  # same estimate fallback
    else:
        raise ValueError("thickness_mode must be 'roi_dt' or 'area_over_perimeter'")

    df = df_nuc3d[["label", "nucleus_voxels"]].copy()
    labels_nuc = df["label"].to_numpy(np.int32, copy=False)

    valid = peri_cnts[labels_nuc] >= int(min_peri_pixels)
    lamina_present = valid & (sig_cnts[labels_nuc] >= int(min_signal_pixels))

    score = (
        float(score_w_z) * peri_p90_z[labels_nuc]
        + float(score_w_thick) * (thick_p90_um[labels_nuc] / (float(thick_scale_um) + 1e-9))
    ).astype(np.float32)

    strategy = str(class_strategy).lower().strip()
    if strategy == "none":
        healthy = np.zeros_like(score, dtype=bool)
        loss = np.zeros_like(score, dtype=bool)
        class_thr_used = np.nan
    elif strategy == "fixed":

        healthy = (
            lamina_present
            & (peri_p90_z[labels_nuc] >= z_p90_min_healthy)
            & (peri_p90_z_global[labels_nuc] >= z_global_p90_min_healthy)
            & (sig_frac[labels_nuc] >= signal_fraction_min_healthy)   # NEW
            & (thick_p90_um[labels_nuc] >= thick_p90_min_um)
        )

        loss = ~healthy
        class_thr_used = np.nan

    elif strategy == "fixed":
        # ------------------------------------------------------------
        # IMPORTANT: Do NOT treat "not healthy" == "loss".
        # Partial rim (microscope limitation) should become UNKNOWN, not LOSS.
        # ------------------------------------------------------------

        # Rescue lamina_present if intensity is strong even with few pixels
        lamina_present = valid & (
            (sig_cnts[labels_nuc] >= int(min_signal_pixels))
            | (peri_p90_z[labels_nuc] >= float(z_p90_min_healthy))
        )

        # HEALTHY: strong evidence (no coverage penalty!)
        healthy = (
            lamina_present
            & (peri_p90_z[labels_nuc] >= float(z_p90_min_healthy))
            & (peri_p90_z_global[labels_nuc] >= float(z_global_p90_min_healthy))
            & (thick_p90_um[labels_nuc] >= float(thick_p90_min_um))
        )

        # LOSS: strong evidence of loss (low signal AND thin)
        loss = (
            valid
            & (peri_p90_z[labels_nuc] <= float(loss_z_p90_max))
            & (thick_p90_um[labels_nuc] <= float(loss_thick_p90_max_um))
        )

        # UNKNOWN: everything else (partial rim / ambiguous)
        unknown = valid & (~healthy) & (~loss)

        class_thr_used = np.nan

    elif strategy == "score_quantile":
        s_valid = score[valid]
        if s_valid.size >= 16:
            thr = float(np.quantile(s_valid, float(score_quantile)))
        else:
            thr = float(np.quantile(score, float(score_quantile))) if score.size else 0.0
        class_thr_used = thr
        healthy = lamina_present & (score >= thr)
        loss = ~healthy
    else:
        raise ValueError("class_strategy must be 'fixed', 'score_quantile', or 'none'")

    # ---------------------------------
    # Fill output DF
    # ---------------------------------
    df["LAMINB1_is_valid"] = valid
    df["LAMINB1_bg_median"] = bg_med[labels_nuc].astype(np.float32)
    df["LAMINB1_bg_sigma"] = bg_sig[labels_nuc].astype(np.float32)
    df["LAMINB1_peri_pixels_2D"] = peri_cnts[labels_nuc].astype(np.int64)
    df["LAMINB1_signal_pixels_2D"] = sig_cnts[labels_nuc].astype(np.int64)
    df["LAMINB1_signal_fraction"] = sig_frac[labels_nuc].astype(np.float32)

    df["LAMINB1_peri_mean_intensity"] = peri_mean[labels_nuc].astype(np.float32)
    df["LAMINB1_signal_mean_intensity"] = sig_mean[labels_nuc].astype(np.float32)
    df["LAMINB1_peri_p90_intensity"] = peri_p90_int[labels_nuc].astype(np.float32)
    df["LAMINB1_peri_p90_z"] = peri_p90_z[labels_nuc].astype(np.float32)
    df["LAMINB1_peri_p90_z_global"] = peri_p90_z_global[labels_nuc].astype(np.float32)


    # thickness outputs (keep old name + add expected names)
    df["LAMINB1_thickness_p90_um"] = thick_p90_um[labels_nuc].astype(np.float32)
    df["LAMINB1_thick_p90_um"] = thick_p90_um[labels_nuc].astype(np.float32)
    df["LAMINB1_thick_p50_um"] = thick_p50_um[labels_nuc].astype(np.float32)

    df["LAMINB1_lamina_present"] = lamina_present
    df["LAMINB1_strength_score"] = score

    if strategy == "none":
        df["LAMINB1_class"] = "unclassified"
        df["LAMINB1_is_healthy"] = False
        df["LAMINB1_is_loss"] = False
    else:
        if use_unknown_class:
            df["LAMINB1_class"] = np.where(healthy, "healthy", np.where(loss, "loss", "unknown"))
            df["LAMINB1_is_unknown"] = (df["LAMINB1_class"] == "unknown")
        else:
            # fallback 2-class: only call loss when confident; otherwise healthy
            df["LAMINB1_class"] = np.where(loss, "loss", "healthy")
            df["LAMINB1_is_unknown"] = False

        df["LAMINB1_is_healthy"] = (df["LAMINB1_class"] == "healthy")
        df["LAMINB1_is_loss"] = (df["LAMINB1_class"] == "loss")


    df["LAMINB1_is_intermediate"] = False
    df["LAMINB1_is_positive"] = df["LAMINB1_is_healthy"]  # positive == healthy

    voxel_vol_um3 = float((px_um ** 2) * z_um)
    df["voxel_volume_um3"] = voxel_vol_um3
    df["nucleus_volume_um3"] = df["nucleus_voxels"].to_numpy(np.float32) * voxel_vol_um3

    summary: Dict[str, Any] = {
        "marker": "LAMINB1",
        "mode": "perinuclear_annulus_local_bg_intensity+thickness",
        "signal_projection": str(signal_projection),
        "annulus_in_px": int(annulus_in_px),
        "annulus_out_px": int(annulus_out_px),
        "bg_inner_px": int(bg_inner_px),
        "bg_outer_px": int(bg_outer_px),
        "bg_min_count": int(bg_min_count),
        "z_thr_signal": float(z_thr_signal),
        "min_signal_pixels": int(min_signal_pixels),
        "min_peri_pixels": int(min_peri_pixels),
        "thickness_mode": str(thickness_mode),
        "class_strategy": str(class_strategy),
        "z_p90_min_healthy": float(z_p90_min_healthy),
        "thick_p90_min_um": float(thick_p90_min_um),
        "score_w_z": float(score_w_z),
        "score_w_thick": float(score_w_thick),
        "thick_scale_um": float(thick_scale_um),
        "score_quantile": float(score_quantile),
        "score_thr_used": float(class_thr_used) if np.isfinite(class_thr_used) else None,
        "n_total_nuclei": int(df.shape[0]),
        "n_valid_nuclei": int(valid.sum()),
        "n_lamina_present": int(lamina_present.sum()),
        "n_healthy_cells": int(df["LAMINB1_is_healthy"].sum()),
        "n_loss_cells": int(df["LAMINB1_is_loss"].sum()),
        "fraction_healthy": float(df["LAMINB1_is_healthy"].mean()) if df.shape[0] else 0.0,
        "fraction_loss": float(df["LAMINB1_is_loss"].mean()) if df.shape[0] else 0.0,
        "n_positive_cells": int(df["LAMINB1_is_positive"].sum()),
        "fraction_positive_cells": float(df["LAMINB1_is_positive"].mean()) if df.shape[0] else 0.0,
    }

    return df, summary, peri_label_map, peri_mask, signal_mask, signal_label_map


# ---------------------------
# Wrapper: save ONE CSV + overlays
# ---------------------------

LAMINB1_DEFAULT_PARAMS: Dict[str, Any] = dict(
    signal_projection="max",
    annulus_in_px=2,
    annulus_out_px=2,
    bg_inner_px=6,
    bg_outer_px=20,
    bg_min_count=128,
    z_thr_signal=3.0,
    min_signal_pixels=8,
    signal_fraction_min_healthy=0.12,
    z_global_p90_min_healthy=2.0,
    z_p90_min_healthy=4.0,
    thick_p90_min_um=0.35,
    class_strategy="fixed",
    score_w_z=1.0,
    score_w_thick=2.0,
    thick_scale_um=0.25,
    score_quantile=0.30,
    min_peri_pixels=40,
    thickness_mode="roi_dt",
)


def run_laminb1_pipeline(
    marker_zyx: np.ndarray,
    nuc_labels_zyx: np.ndarray,
    nuc_labels_2d: np.ndarray,
    df_nuc3d: pd.DataFrame,
    px_um: float,
    z_um: float,
    out_dir: Path,
    img_name: str,
    dapi_mip_u8: Optional[np.ndarray] = None,
    save_raw_midZ: bool = False,
    params: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    p = dict(LAMINB1_DEFAULT_PARAMS)
    if params:
        p.update(params)

    if save_raw_midZ:
        save_raw_slice(marker_zyx, out_dir, img_name, channel_name="LAMINB1")

    df, summary, peri_label_map, peri_mask, signal_mask, signal_label_map = laminb1_metrics_perinuclear_annulus(
        marker_zyx=marker_zyx,
        nuc_labels_zyx=nuc_labels_zyx,
        df_nuc3d=df_nuc3d,
        px_um=float(px_um),
        z_um=float(z_um),
        **p,
    )

    df.to_csv(out_dir / f"{img_name}_LAMINB1_per_nucleus.csv", index=False)
    pd.DataFrame([summary]).to_csv(out_dir / f"{img_name}_LAMINB1_summary.csv", index=False)

    lamin_mip_u8 = make_mip_uint8(marker_zyx)
    iio.imwrite(out_dir / f"{img_name}_LAMINB1_raw_MIP.png", lamin_mip_u8)
    iio.imwrite(out_dir / f"{img_name}_LAMINB1_periBand_MIP.png", (peri_mask.astype(np.uint8) * 255))
    iio.imwrite(out_dir / f"{img_name}_LAMINB1_signal_MIP.png", (signal_mask.astype(np.uint8) * 255))

    if dapi_mip_u8 is not None:
        dapi_mip_u8 = np.asarray(dapi_mip_u8, dtype=np.uint8)
        merge_sig = merge_dapi_lamin_mask_png(dapi_mip_u8, lamin_mip_u8, signal_mask)
        iio.imwrite(out_dir / f"{img_name}_DAPI_LAMIN_signalOverlay.png", merge_sig)

    loss_labels = df.loc[df["LAMINB1_is_loss"], "label"].astype(int).to_numpy()
    healthy_labels = df.loc[df["LAMINB1_is_healthy"], "label"].astype(int).to_numpy()

    base = dapi_mip_u8 if dapi_mip_u8 is not None else lamin_mip_u8
    iio.imwrite(
        out_dir / f"{img_name}_LAMINB1_loss_boundaries.png",
        overlay_boundaries(base, nuc_labels_2d, loss_labels, color_bgr=(255, 0, 0), thick=1),
    )
    iio.imwrite(
        out_dir / f"{img_name}_LAMINB1_healthy_boundaries.png",
        overlay_boundaries(base, nuc_labels_2d, healthy_labels, color_bgr=(0, 255, 0), thick=1),
    )

    if "LAMINB1_strength_score" in df.columns and df["LAMINB1_is_valid"].any():
        valid_df = df[df["LAMINB1_is_valid"]]
        if len(valid_df) >= 20:
            thr = float(np.quantile(valid_df["LAMINB1_strength_score"].to_numpy(np.float32), 0.90))
            top_labels = valid_df.loc[valid_df["LAMINB1_strength_score"] >= thr, "label"].astype(int).to_numpy()
            iio.imwrite(
                out_dir / f"{img_name}_LAMINB1_top10pctScore_boundaries.png",
                overlay_boundaries(base, nuc_labels_2d, top_labels, color_bgr=(0, 255, 255), thick=1),
            )

    return df, summary
