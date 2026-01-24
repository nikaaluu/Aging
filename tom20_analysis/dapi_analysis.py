"""
DAPI-specific analysis:
- 2D nuclei segmentation (Cellpose on projection)
- 2D per-nucleus geometry + DAPI intensity
- Upgrade 2D nuclei → 3D labels via seeded watershed
"""

from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd
from typing import Optional

import imageio.v2 as iio
from tifffile import imwrite as tiff_imwrite

from scipy.ndimage import gaussian_filter, binary_dilation
from skimage.filters import threshold_otsu
from skimage.morphology import (
    remove_small_objects,
    binary_opening,
    disk,
)
from skimage.measure import regionprops_table, label as sk_label
from skimage import measure
from skimage.segmentation import watershed
from skimage.color import label2rgb


# -------------------------------------------------------------------------
# Helpers (duplicated here to keep module self-contained)
# -------------------------------------------------------------------------

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def norm_img(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    p1, p99 = np.percentile(a, [1, 99])
    if not np.isfinite(p1) or not np.isfinite(p99) or p99 <= p1:
        lo, hi = float(a.min()), float(a.max())
        if hi <= lo:
            hi = lo + 1.0
    else:
        lo, hi = p1, p99
    return np.clip((a - lo) / (hi - lo + 1e-8), 0, 1)


@lru_cache(maxsize=128)
def _selem_disk(r: int):
    return disk(max(1, int(r)))


# -------------------------------------------------------------------------
# DAPI segmentation (2D, Cellpose)
# -------------------------------------------------------------------------

DEFAULT_DAPI_PARAMS = dict(
    diameter=None,
    cellprob_threshold=-0.5,
    flow_threshold=0.4,
    min_size=100,  # before 40
)


def segment_dapi(
    img_cyx: np.ndarray,
    dapi_channel: int,
    cellpose_model,
    params: Optional[dict] = None,
) -> np.ndarray:
    """
    2D DAPI nuclei segmentation on projection (MedIP).
    - img_cyx: C,Y,X projected image
    - dapi_channel: index of DAPI channel in C
    - cellpose_model: CellposeModel instance from main
    """
    x = img_cyx[dapi_channel].astype(np.float32)
    x /= x.max() + 1e-8

    if params is None:
        params = DEFAULT_DAPI_PARAMS

    print(f"[Cellpose] kind=DAPI channels=[0,0] params={params}")
    masks, flows, styles = cellpose_model.eval(x, channels=[0, 0], **params)

    if masks.max() == 0:
        print("[WARN] Cellpose found 0 masks for DAPI, falling back to Otsu.")
        thr = threshold_otsu(x)
        masks = sk_label(x > thr)

    return masks


# -------------------------------------------------------------------------
# Per-nucleus 2D features
# -------------------------------------------------------------------------

def extract_dapi_features(
    img_cyx: np.ndarray,
    masks: np.ndarray,
    marker_channels: dict,
) -> pd.DataFrame:
    """
    Generic per-nucleus 2D features (geometry + intensities for given markers).
    You typically pass marker_channels = {"DAPI": dapi_channel}.
    """
    geom = regionprops_table(
        masks,
        properties=["label", "area", "eccentricity", "centroid"],
    )
    out = pd.DataFrame(geom).rename(
        columns={
            "area": "nucleus_area_px",
            "eccentricity": "nucleus_eccentricity",
            "centroid-0": "nucleus_cy_px",
            "centroid-1": "nucleus_cx_px",
        }
    )

    valid_markers = []
    for marker_name, ch_idx in marker_channels.items():
        if ch_idx >= img_cyx.shape[0]:
            continue
        marker_img = np.asarray(img_cyx[ch_idx], dtype=np.float32, order="C")
        inten = regionprops_table(
            masks,
            intensity_image=marker_img,
            properties=["label", "mean_intensity", "max_intensity"],
        )
        df_int = (
            pd.DataFrame(inten)
            .add_prefix(f"{marker_name}_")
            .rename(columns={f"{marker_name}_label": "label"})
        )
        out = pd.merge(out, df_int, on="label", how="left")
        valid_markers.append(marker_name)

    geom_cols = [
        "nucleus_area_px",
        "nucleus_eccentricity",
        "nucleus_cy_px",
        "nucleus_cx_px",
    ]
    inten_cols = []
    for m in valid_markers:
        inten_cols += [f"{m}_mean_intensity", f"{m}_max_intensity"]

    ordered = ["label"] + \
        [c for c in geom_cols if c in out.columns] + \
        [c for c in inten_cols if c in out.columns]
    return out[ordered]


# -------------------------------------------------------------------------
# 3D nuclei from 2D seeds (seeded 3D watershed)
# -------------------------------------------------------------------------

def _zwise_otsu_mask(vol_zyx: np.ndarray) -> np.ndarray:
    """Per-slice Otsu to build a clean 3D DAPI mask."""
    Z = vol_zyx.shape[0]
    m = np.zeros_like(vol_zyx, dtype=bool)
    for z in range(Z):
        sl = vol_zyx[z].astype(np.float32)
        if np.any(np.isfinite(sl)):
            thr = threshold_otsu(sl)
        else:
            thr = float(np.median(sl))
        m[z] = sl > thr
    m = binary_opening(m, footprint=np.ones((3, 3, 3), bool))
    m = remove_small_objects(m, min_size=300)
    return m


def _seed_markers_from_2d(dapi_labels_2d: np.ndarray, dilate_xy: int = 1) -> np.ndarray:
    """
    Create a 2D marker map from a 2D label map (optional tiny XY dilation).
    """
    if dilate_xy > 0:
        bin2d = dapi_labels_2d > 0
        bin2d = binary_dilation(bin2d, structure=_selem_disk(dilate_xy))
        markers2d = dapi_labels_2d.copy()
    else:
        markers2d = dapi_labels_2d
    return markers2d.astype(np.int32, copy=False)


def _drop_small_labels(lbl: np.ndarray, min_size: int) -> np.ndarray:
    """Zero out labels with voxel count < min_size, preserving IDs."""
    flat = lbl.ravel()
    counts = np.bincount(flat)
    if len(counts) <= 1:
        return lbl
    small_ids = np.where((counts > 0) & (counts < min_size))[0]
    if len(small_ids):
        mask_small = np.isin(flat, small_ids)
        flat[mask_small] = 0
    return lbl


def nuclei_3d_from_2d_seeds(
    dapi_zyx: np.ndarray,
    dapi_labels_2d: np.ndarray,
    px_um: float,
    z_um: float,
    smooth_sigma_xyz=(0.5, 0.8, 0.8),
    seed_dilate_xy: int = 1,
    save_preview_to: Optional[dict] = None,
    preview_name: str = "nuclei3D",
) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Upgrade 2D Cellpose nuclei (MedIP) to 3D voxel-accurate labels via seeded 3D
    watershed on DAPI.
    Returns:
      labels_zyx (int32)
      df (per-nucleus: voxels, volume_um3, height_um, etc.)
    """
    sig_z, sig_y, sig_x = smooth_sigma_xyz
    dapi_smooth = gaussian_filter(
        dapi_zyx.astype(np.float32, copy=False),
        sigma=(sig_z, sig_y, sig_x),
    )

    mask3d = _zwise_otsu_mask(dapi_smooth)

    Z, Y, X = dapi_zyx.shape
    markers_zyx = np.zeros((Z, Y, X), dtype=np.int32)
    markers2d = _seed_markers_from_2d(dapi_labels_2d, dilate_xy=seed_dilate_xy)
    markers_zyx[:] = markers2d
    markers_zyx[~mask3d] = 0

    grad = -dapi_smooth
    labels_zyx = watershed(grad, markers=markers_zyx, mask=mask3d).astype(
        np.int32, copy=False
    )
    labels_zyx = _drop_small_labels(labels_zyx, min_size=300).astype(
        np.int32, copy=False
    )

    props = measure.regionprops_table(
        labels_zyx,
        intensity_image=dapi_zyx.astype(np.float32, copy=False),
        properties=("label", "area", "bbox", "mean_intensity", "max_intensity"),
    )
    df = pd.DataFrame(props)
    if not df.empty:
        df.rename(columns={"area": "nucleus_voxels"}, inplace=True)
        df["volume_um3"] = df["nucleus_voxels"] * (px_um * px_um * z_um)
        zmin = df["bbox-0"].to_numpy()
        zmax = df["bbox-3"].to_numpy()
        df["height_vox"] = (zmax - zmin).astype(int)
        df["height_um"] = df["height_vox"] * z_um
        df["equiv_radius_um"] = (
            (3.0 * df["volume_um3"]) / (4.0 * np.pi)
        ) ** (1.0 / 3.0)
    else:
        df = pd.DataFrame(
            columns=[
                "label",
                "nucleus_voxels",
                "volume_um3",
                "height_vox",
                "height_um",
                "mean_intensity",
                "max_intensity",
                "equiv_radius_um",
            ]
        )

    if save_preview_to is not None:
        ensure_dir(save_preview_to)
        labels_mip = labels_zyx.max(axis=0).astype(np.int32)
        base = dapi_zyx.max(0)
        overlay = label2rgb(
            labels_mip,
            image=norm_img(base),
            alpha=0.35,
            bg_label=0,
        )
        iio.imwrite(
            save_preview_to / f"{preview_name}_labels_MIP.png",
            (overlay * 255).astype(np.uint8),
            compress_level=4,
        )
        tiff_imwrite(
            str(save_preview_to / f"{preview_name}_labels_3D.tif"),
            labels_zyx.astype(np.uint16),
            imagej=True,
            metadata={"spacing": z_um, "unit": "um"},
        )

    return labels_zyx, df
