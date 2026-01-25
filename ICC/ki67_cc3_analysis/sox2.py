# sox2.py
import numpy as np
import cv2
from typing import Optional, Dict, Tuple
from pathlib import Path

from skimage.morphology import remove_small_objects, white_tophat, disk
from skimage.segmentation import clear_border, find_boundaries
from skimage.measure import regionprops_table

import tifffile as tiff
import imageio.v2 as iio
import pandas as pd


# -------------------------------------------------------------------------
# Basic helpers 
# -------------------------------------------------------------------------

def to_u8(a: np.ndarray) -> np.uint8:
    return cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def tophat(u8: np.ndarray, r: int) -> np.uint8:
    f = u8.astype(np.float32) / 255.0
    th = white_tophat(f, disk(max(1, int(r))))
    return to_u8(th)


# -------------------------------------------------------------------------
# 1) 3D SOX2 mask (slice-wise) – analogous to DAPI mask3d_slicewise
# -------------------------------------------------------------------------

def mask3d_slicewise(
    stack_zyx: np.ndarray,
    params: dict,
    constrain_2d: Optional[np.ndarray] = None,
    debug_dirs: Optional[Dict[str, Path]] = None,
    img_name: Optional[str] = None,
    proj_label: str = "MIP",
) -> np.ndarray:
    """
    Build a 3D SOX2 mask slice-by-slice from a (Z,Y,X) stack.

    If debug_dirs is given (e.g. preview_dirs["sox2"]), we save:

      Raw/:
        <img>_<proj>_SOX2_raw3D_u8.tif
        <img>_<proj>_SOX2_raw3D_MIP.png

      Tophat/:
        <img>_<proj>_SOX2_tophat3D_u8.tif
        <img>_<proj>_SOX2_tophat3D_MIP.png

      Threshold/:
        <img>_<proj>_SOX2_threshInit3D.tif
        <img>_<proj>_SOX2_threshInit3D_MIP.png

      Mask/:
        <img>_<proj>_SOX2_mask3D.tif
        <img>_<proj>_SOX2_mask3D_MIP.png
    """
    Z, Y, X = stack_zyx.shape
    out = np.zeros((Z, Y, X), dtype=bool)

    save_debug = debug_dirs is not None and img_name is not None
    if save_debug:
        raw3d_u8 = np.zeros((Z, Y, X), dtype=np.uint8)
        tophat3d_u8 = np.zeros((Z, Y, X), dtype=np.uint8)
        thr_init3d = np.zeros((Z, Y, X), dtype=bool)
        thr_final3d = np.zeros((Z, Y, X), dtype=bool)

    for z in range(Z):
        # 1) raw slice → u8
        u8 = to_u8(stack_zyx[z])
        if save_debug:
            raw3d_u8[z] = u8

        # 2) optional tophat
        if params.get("use_tophat", True):
            u8_th = tophat(u8, params.get("tophat_r", 1))
        else:
            u8_th = u8
        if save_debug:
            tophat3d_u8[z] = u8_th

        # 3) percentile threshold
        thr = u8_th > np.percentile(u8_th, params.get("guide_pct", 70))

        # 4) restrict to 2D nuclei union if provided
        if constrain_2d is not None:
            thr &= constrain_2d

        if save_debug:
            thr_init3d[z] = thr

        # 5) clean up
        thr = remove_small_objects(thr, min_size=params.get("min_size", 1))
        thr = clear_border(thr)

        out[z] = thr
        if save_debug:
            thr_final3d[z] = thr

    if save_debug:
        raw_dir = debug_dirs["raw"]
        top_dir = debug_dirs["tophat"]
        thr_dir = debug_dirs["threshold"]
        mask_dir = debug_dirs["mask"]

        raw_dir.mkdir(parents=True, exist_ok=True)
        top_dir.mkdir(parents=True, exist_ok=True)
        thr_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        # 3D stacks
        tiff.imwrite(
            raw_dir / f"{img_name}_{proj_label}_SOX2_raw3D_u8.tif",
            raw3d_u8,
            imagej=True,
        )
        tiff.imwrite(
            top_dir / f"{img_name}_{proj_label}_SOX2_tophat3D_u8.tif",
            tophat3d_u8,
            imagej=True,
        )
        tiff.imwrite(
            thr_dir / f"{img_name}_{proj_label}_SOX2_threshInit3D.tif",
            (thr_init3d.astype(np.uint8) * 255),
            imagej=True,
        )
        tiff.imwrite(
            mask_dir / f"{img_name}_{proj_label}_SOX2_mask3D.tif",
            (thr_final3d.astype(np.uint8) * 255),
            imagej=True,
        )

        # 2D MIPs
        mip_raw = raw3d_u8.max(axis=0)
        mip_top = tophat3d_u8.max(axis=0)
        mip_thr = (thr_init3d.astype(np.uint8) * 255).max(axis=0)
        mip_mask = (thr_final3d.astype(np.uint8) * 255).max(axis=0)

        iio.imwrite(
            raw_dir / f"{img_name}_{proj_label}_SOX2_raw3D_MIP.png",
            mip_raw,
        )
        iio.imwrite(
            top_dir / f"{img_name}_{proj_label}_SOX2_tophat3D_MIP.png",
            mip_top,
        )
        iio.imwrite(
            thr_dir / f"{img_name}_{proj_label}_SOX2_threshInit3D_MIP.png",
            mip_thr,
        )
        iio.imwrite(
            mask_dir / f"{img_name}_{proj_label}_SOX2_mask3D_MIP.png",
            mip_mask,
        )

    return out


# -------------------------------------------------------------------------
# 2) SOX2 overlays (2D)
# -------------------------------------------------------------------------

def sox2_overlay(
    u8_sox2: np.ndarray,
    nuc_lab: np.ndarray,
    color=(0, 255, 0),
    thick: int = 2,
) -> np.ndarray:
    """
    Overlay nucleus boundaries on a SOX2 2D image (uint8).
    """
    rgb = np.dstack([u8_sox2] * 3)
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
# 3) Per-nucleus SOX2 3D metrics (for main script)
# -------------------------------------------------------------------------

def sox2_3d_metrics(
    nuc_labels_zyx: np.ndarray,
    sox2_zyx: np.ndarray,
    px_um: float,
    z_um: float,
    save_preview_to: Optional[Path] = None,
    base_name: str = "",
    preview_mode: str = "max",
    norm_percentile: float = 99.0,
    min_rel_intensity: float = 0.15,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Compute 3D SOX2 metrics per nucleus, but with a vectorised core
    (no gigantic per-voxel DataFrame).

    Returns:
      df with:
        - label
        - nucleus_voxels
        - SOX2_mean_intensity_3D
        - SOX2_max_intensity_3D
        - SOX2_int_sum_3D
        - SOX2_bright_voxels_3D
        - SOX2_bright_fraction_3D
      summary dict (unchanged idea).
    """
    sox2 = sox2_zyx.astype(np.float32, copy=False)

    # --- normalisation by high percentile ---
    vals = sox2[sox2 > 0]
    if vals.size > 0:
        p = np.percentile(vals, norm_percentile)
        if p <= 0:
            p = float(vals.max())
    else:
        p = 1.0
    if p <= 0:
        p = 1.0

    sox2_norm = np.clip(sox2 / p, 0.0, 1.0)

    labels_1d = nuc_labels_zyx.ravel()
    inten_1d = sox2_norm.ravel()
    valid = labels_1d > 0

    if not np.any(valid):
        df = pd.DataFrame(
            {
                "label": [],
                "nucleus_voxels": [],
                "SOX2_mean_intensity_3D": [],
                "SOX2_max_intensity_3D": [],
                "SOX2_int_sum_3D": [],
                "SOX2_bright_voxels_3D": [],
                "SOX2_bright_fraction_3D": [],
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

        # per-label voxel count & intensity sums
        voxel_counts = np.bincount(lab, minlength=max_label + 1)
        sum_inten = np.bincount(lab, weights=inten, minlength=max_label + 1)

        # per-label max intensity
        max_inten = np.zeros(max_label + 1, dtype=np.float32)
        np.maximum.at(max_inten, lab, inten)

        # bright voxels (relative threshold in normalized space)
        bright = inten >= float(min_rel_intensity)
        bright_counts = np.bincount(
            lab, weights=bright.astype(np.int32), minlength=max_label + 1
        )

        # only labels that really exist and > 0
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
                "SOX2_mean_intensity_3D": mean_inten,
                "SOX2_max_intensity_3D": max_inten[labels],
                "SOX2_int_sum_3D": sum_inten[labels],
                "SOX2_bright_voxels_3D": bright_counts[labels].astype(int),
            }
        )

        df["SOX2_bright_fraction_3D"] = np.where(
            df["nucleus_voxels"] > 0,
            df["SOX2_bright_voxels_3D"] / df["nucleus_voxels"],
            0.0,
        )

        summary = {
            "n_total_nuclei": int(df.shape[0]),
            "norm_percentile": float(norm_percentile),
            "norm_value": float(p),
            "min_rel_intensity": float(min_rel_intensity),
        }

    # ---------- overlay preview (unchanged idea) ----------
    if save_preview_to is not None:
        save_preview_to.mkdir(parents=True, exist_ok=True)

        if preview_mode.lower() == "max":
            sox2_mip = sox2_zyx.max(axis=0)
        elif preview_mode.lower() == "mean":
            sox2_mip = sox2_zyx.mean(axis=0)
        elif preview_mode.lower() == "median":
            sox2_mip = np.median(sox2_zyx, axis=0)
        else:
            sox2_mip = sox2_zyx.max(axis=0)

        # percentile contrast (similar to ImageJ auto)
        lo, hi = np.percentile(sox2_mip, [1, 99])
        if hi <= lo:
            hi = lo + 1.0
        sox2_norm2d = np.clip((sox2_mip - lo) / (hi - lo), 0.0, 1.0)
        u8_sox2 = (sox2_norm2d * 255.0 + 0.5).astype(np.uint8)

        labels_2d = nuc_labels_zyx.max(axis=0)
        ov = sox2_overlay(u8_sox2, labels_2d, color=(0, 255, 0), thick=2)

        iio.imwrite(
            save_preview_to / f"{base_name}_SOX2_3D_overlay.png",
            ov.astype(np.uint8),
        )

    return df, summary
