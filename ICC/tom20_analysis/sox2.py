# sox2_analysis.py
"""
SOX2-specific analysis:
- 2D SOX2 segmentation (Cellpose on projection)
- 3D SOX2 intensity + positive-volume metrics inside 3D nuclei
"""

from pathlib import Path

from typing import Optional
import numpy as np
import pandas as pd

import imageio.v2 as iio
from tifffile import imwrite as tiff_imwrite

from skimage.filters import threshold_otsu
from skimage import measure
from skimage.measure import regionprops_table


# -------------------------------------------------------------------------
# Small helper for binary projection (used only for previews)
# -------------------------------------------------------------------------

def _project_binary_zyx(vol_zyx: np.ndarray, mode: str) -> np.ndarray:
    mode = mode.lower()
    Z = vol_zyx.shape[0]
    if mode == "max":
        return vol_zyx.max(axis=0)
    elif mode == "mean":
        return (vol_zyx.mean(axis=0) >= 0.5)
    elif mode == "median":
        return vol_zyx.sum(axis=0) >= ((Z + 1) // 2)
    else:
        raise ValueError(f"Unknown projection mode: {mode}")


# -------------------------------------------------------------------------
# SOX2 segmentation (2D, Cellpose)
# -------------------------------------------------------------------------

DEFAULT_SOX2_PARAMS = dict(
    diameter=None,
    cellprob_threshold=-0.5,   # -6 = least strict
    flow_threshold=0.4,      # 0.3-0.5 for fuzzier objects
    min_size=100,            # remove specks
)

def segment_sox2(
    img_cyx: np.ndarray,
    sox2_channel: int,
    cellpose_model,
    params: Optional[dict] = None,
) -> np.ndarray:
    """
    2D SOX2 segmentation on projection (MedIP).
    """
    from skimage.measure import label as sk_label

    x = img_cyx[sox2_channel].astype(np.float32)
    x /= x.max() + 1e-8

    if params is None:
        params = DEFAULT_SOX2_PARAMS

    print(f"[Cellpose] kind=SOX2 channels=[0,0] params={params}")
    masks, flows, styles = cellpose_model.eval(x, channels=[0, 0], **params)

    if masks.max() == 0:
        print("[WARN] Cellpose found 0 masks for SOX2, falling back to Otsu.")
        thr = threshold_otsu(x)
        masks = sk_label(x > thr)

    return masks


# -------------------------------------------------------------------------
# 3D SOX2 metrics inside 3D nuclei
# -------------------------------------------------------------------------

def sox2_3d_metrics(
    nuc_labels_zyx: np.ndarray,
    sox2_zyx: np.ndarray,
    px_um: float,
    z_um: float,
    save_preview_to: Optional[Path] = None,
    base_name: Optional[str] = None,
    preview_mode: str = "median",
) -> tuple[pd.DataFrame, Optional[np.ndarray]]:
    """
    Compute SOX2 metrics inside 3D nuclei volume:
    - mean/max intensity
    - total intensity sum
    - positive voxels (Otsu inside nuclei only) and fraction
    - positive volume (µm^3)

    Returns:
      df_sox2 (per nucleus, keyed by 'label')
      sox2_pos_zyx (binary 3D mask of SOX2-positive voxels) OR None if previews off
    """
    sox2_f = sox2_zyx.astype(np.float32, copy=False)

    props = measure.regionprops_table(
        nuc_labels_zyx,
        intensity_image=sox2_f,
        properties=("label", "mean_intensity", "max_intensity"),
    )
    df = pd.DataFrame(props).rename(
        columns={
            "mean_intensity": "SOX2_mean_intensity_3D",
            "max_intensity": "SOX2_max_intensity_3D",
        }
    )

    flat_lbl = nuc_labels_zyx.ravel().astype(np.int64)
    flat_int = sox2_f.ravel()
    nlab = int(flat_lbl.max())
    vox_counts = np.bincount(flat_lbl, minlength=nlab + 1).astype(np.int64)
    sum_by = np.bincount(flat_lbl, weights=flat_int, minlength=nlab + 1)

    if not df.empty:
        lab_idx = df["label"].to_numpy().astype(np.int64)
        df["SOX2_intensity_sum_3D"] = sum_by[lab_idx]
    else:
        df["SOX2_intensity_sum_3D"] = []

    # Global Otsu only within nuclei voxels → binary SOX2 mask
    in_nuc = flat_lbl > 0
    if np.any(in_nuc):
        thr = threshold_otsu(flat_int[in_nuc])
    else:
        thr = threshold_otsu(flat_int) if flat_int.size else 0.0

    sox2_pos = sox2_f > thr
    sox2_pos_zyx = sox2_pos & (nuc_labels_zyx > 0)

    pos_counts = np.bincount(
        flat_lbl,
        weights=sox2_pos.ravel().astype(np.float32),
        minlength=nlab + 1,
    )
    voxel_um3 = px_um * px_um * z_um

    if not df.empty:
        df["SOX2_pos_voxels_3D"] = pos_counts[lab_idx].astype(np.int64)
        df["SOX2_pos_volume_um3"] = df["SOX2_pos_voxels_3D"] * voxel_um3
        df["SOX2_pos_fraction_3D"] = np.divide(
            df["SOX2_pos_voxels_3D"],
            np.maximum(vox_counts[lab_idx], 1),
            out=np.zeros_like(df["SOX2_pos_voxels_3D"], dtype=np.float32),
            where=np.maximum(vox_counts[lab_idx], 1) > 0,
        )
    else:
        for c in (
            "SOX2_pos_voxels_3D",
            "SOX2_pos_volume_um3",
            "SOX2_pos_fraction_3D",
        ):
            df[c] = []

    # Optional previews (2D & 3D)
    if save_preview_to is not None and base_name is not None:
        try:
            proj = _project_binary_zyx(sox2_pos_zyx, preview_mode)
            iio.imwrite(
                save_preview_to / f"{base_name}_SOX2pos_{preview_mode.upper()}.png",
                (proj.astype(np.uint8) * 255),
                compress_level=4,
            )
            tiff_imwrite(
                str(save_preview_to / f"{base_name}_SOX2pos_3D.tif"),
                (sox2_pos_zyx.astype(np.uint8) * 255),
                imagej=True,
                metadata={"spacing": z_um, "unit": "um"},
            )
        except Exception as e:
            print(f"[WARN] Could not export SOX2 3D previews: {e}")

    return df, sox2_pos_zyx
