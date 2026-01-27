from typing import Tuple, Dict
import numpy as np
import pandas as pd

def foxa2_brightspots_3d(
    marker_zyx: np.ndarray,
    nuc_labels_zyx: np.ndarray,
    df_nuc3d: pd.DataFrame,
    px_um: float,
    z_um: float,
    global_percentile: float = 99.2,   # try 99.0–99.7
    min_bright_voxels: int = 30,       # tune
    min_bright_fraction: float = 0.03, # tune (3% of nuclear voxels)
    top_fraction: float = 0.90,        # keep top 10% among candidates
) -> Tuple[pd.DataFrame, Dict[str, float], np.ndarray]:
    """
    FOXA2 "brightest spots" positivity inside nuclei (FULL 3D).

    Returns:
      df_foxa2: per-nucleus metrics incl FOXA2_is_positive
      summary:  per-image summary dict
      bright_mask_zyx: 3D bool mask of bright FOXA2 voxels (inside nuclei)
    """
    if marker_zyx.shape != nuc_labels_zyx.shape:
        raise ValueError(f"marker_zyx and nuc_labels_zyx must match: {marker_zyx.shape} vs {nuc_labels_zyx.shape}")

    marker = marker_zyx.astype(np.float32, copy=False)
    labels = nuc_labels_zyx.astype(np.int32, copy=False)
    inside = labels > 0

    voxel_vol = (px_um ** 2) * z_um

    # --- intensity threshold based on inside-nucleus voxels ---
    vals = marker[inside]
    vals = vals[np.isfinite(vals)]
    if vals.size > 0:
        thr_int = float(np.percentile(vals, global_percentile))
        if thr_int <= 0:
            thr_int = float(vals.max())
    else:
        thr_int = 0.0

    if thr_int <= 0:
        bright_mask = np.zeros_like(marker, dtype=bool)
    else:
        bright_mask = inside & (marker >= thr_int)

    # --- vectorized: bright voxels per nucleus ---
    labels_all = labels.ravel()
    bright_all = bright_mask.ravel().astype(np.uint8)
    valid = labels_all > 0

    labels_nuc = df_nuc3d["label"].to_numpy().astype(np.int32)
    nucleus_voxels = df_nuc3d["nucleus_voxels"].to_numpy().astype(np.int64)

    if np.any(valid):
        lab = labels_all[valid]
        br = bright_all[valid]
        max_label = int(lab.max())
        bright_counts = np.bincount(lab, weights=br, minlength=max_label + 1)
        bright_per_label = bright_counts[labels_nuc]
    else:
        bright_per_label = np.zeros_like(labels_nuc, dtype=np.int64)

    df = df_nuc3d[["label", "nucleus_voxels"]].copy()

    df["FOXA2_bright_voxels_3D"] = bright_per_label.astype(int)
    df["FOXA2_bright_fraction_3D"] = np.where(
        nucleus_voxels > 0,
        bright_per_label / nucleus_voxels,
        0.0,
    )

    # --- absolute filter ---
    abs_bool = (
        (df["FOXA2_bright_voxels_3D"] >= int(min_bright_voxels)) &
        (df["FOXA2_bright_fraction_3D"] >= float(min_bright_fraction))
    )

    # --- relative filter: keep only top X% among nonzero ---
    if top_fraction <= 0:
        rel_thr = float("nan")
        rel_bool = np.ones(df.shape[0], dtype=bool)
    else:
        frac_vals = df["FOXA2_bright_fraction_3D"].to_numpy()
        valid_frac = frac_vals > 0
        if np.any(valid_frac):
            rel_thr = float(np.quantile(frac_vals[valid_frac], top_fraction))
            rel_thr = max(float(min_bright_fraction), rel_thr)
        else:
            rel_thr = float(min_bright_fraction)
        rel_bool = df["FOXA2_bright_fraction_3D"] >= rel_thr

    pos_bool = abs_bool & rel_bool
    df["FOXA2_is_positive"] = pos_bool

    # convenience “positive voxels” fields (0 for negatives)
    df["FOXA2_pos_voxels_3D"] = np.where(pos_bool, df["FOXA2_bright_voxels_3D"], 0).astype(int)
    df["FOXA2_pos_volume_um3"] = df["FOXA2_pos_voxels_3D"] * voxel_vol
    df["FOXA2_pos_fraction_3D"] = np.where(
        nucleus_voxels > 0,
        df["FOXA2_pos_voxels_3D"] / nucleus_voxels,
        0.0,
    )

    summary = {
        "marker": "FOXA2",
        "n_total_nuclei": int(df.shape[0]),
        "n_positive_cells": int(pos_bool.sum()),
        "fraction_positive_cells": float(pos_bool.mean()) if df.shape[0] else 0.0,
        "global_percentile": float(global_percentile),
        "intensity_threshold": float(thr_int),
        "min_bright_voxels": int(min_bright_voxels),
        "min_bright_fraction": float(min_bright_fraction),
        "top_fraction": float(top_fraction),
        "rel_thr_used": float(rel_thr),
    }

    return df, summary, bright_mask
