import numpy as np
import cv2
from typing import Optional, Dict
from pathlib import Path

from skimage.morphology import remove_small_objects, white_tophat, disk
from skimage.segmentation import clear_border, find_boundaries
from cellpose import models, core

import tifffile as tiff
import imageio.v2 as iio


def to_u8(a: np.ndarray) -> np.uint8:
    return cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

def tophat(u8: np.ndarray, r: int) -> np.uint8:
    from skimage.morphology import white_tophat, disk
    f = u8.astype(np.float32)/255.0
    th = white_tophat(f, disk(max(1,int(r))))
    return to_u8(th)

def mask3d_slicewise(
    stack_zyx: np.ndarray,
    params: dict,
    constrain_2d: Optional[np.ndarray] = None,
    debug_dirs: Optional[Dict[str, Path]] = None,
    img_name: Optional[str] = None,
    proj_label: str = "MIP",
) -> np.ndarray:
    """
    Build a 3D DAPI mask slice-by-slice from a (Z,Y,X) stack.

    If debug_dirs is given (e.g. preview_dirs["dapi"]), we save:

      Raw/:
        <img>_<proj>_DAPI_raw3D_u8.tif
        <img>_<proj>_DAPI_raw3D_MIP.png

      Tophat/:
        <img>_<proj>_DAPI_tophat3D_u8.tif
        <img>_<proj>_DAPI_tophat3D_MIP.png

      Threshold/:
        <img>_<proj>_DAPI_threshInit3D.tif      (after percentile + constrain_2d)
        <img>_<proj>_DAPI_threshInit3D_MIP.png

      Mask/:
        <img>_<proj>_DAPI_mask3D.tif            (after remove_small_objects + clear_border)
        <img>_<proj>_DAPI_mask3D_MIP.png
    """
    Z, Y, X = stack_zyx.shape
    out = np.zeros((Z, Y, X), dtype=bool)

    # Debug volumes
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

    # Save debug stacks / MIPs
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
            raw_dir / f"{img_name}_{proj_label}_DAPI_raw3D_u8.tif",
            raw3d_u8,
            imagej=True,
        )
        tiff.imwrite(
            top_dir / f"{img_name}_{proj_label}_DAPI_tophat3D_u8.tif",
            tophat3d_u8,
            imagej=True,
        )
        tiff.imwrite(
            thr_dir / f"{img_name}_{proj_label}_DAPI_threshInit3D.tif",
            (thr_init3d.astype(np.uint8) * 255),
            imagej=True,
        )
        tiff.imwrite(
            mask_dir / f"{img_name}_{proj_label}_DAPI_mask3D.tif",
            (thr_final3d.astype(np.uint8) * 255),
            imagej=True,
        )

        # 2D MIPs
        mip_raw = raw3d_u8.max(axis=0)
        mip_top = tophat3d_u8.max(axis=0)
        mip_thr = (thr_init3d.astype(np.uint8) * 255).max(axis=0)
        mip_mask = (thr_final3d.astype(np.uint8) * 255).max(axis=0)

        iio.imwrite(
            raw_dir / f"{img_name}_{proj_label}_DAPI_raw3D_MIP.png",
            mip_raw,
        )
        iio.imwrite(
            top_dir / f"{img_name}_{proj_label}_DAPI_tophat3D_MIP.png",
            mip_top,
        )
        iio.imwrite(
            thr_dir / f"{img_name}_{proj_label}_DAPI_threshInit3D_MIP.png",
            mip_thr,
        )
        iio.imwrite(
            mask_dir / f"{img_name}_{proj_label}_DAPI_mask3D_MIP.png",
            mip_mask,
        )

    return out

def make_cellpose_model(model_type="cyto3", use_gpu=False):
    core.use_gpu(use_gpu)
    return models.CellposeModel(gpu=use_gpu, model_type=model_type)

def segment_nuclei_2d(u8_dapi: np.ndarray, cp_model, flow_thr: float, cellprob_thr: float) -> np.ndarray:
    nuc_lab, _, _ = cp_model.eval(
        u8_dapi, batch_size=1, normalize=True,
        flow_threshold=flow_thr, cellprob_threshold=cellprob_thr
    )
    return nuc_lab.astype(np.int32)

def dapi_overlay(u8_dapi: np.ndarray, nuc_lab: np.ndarray, color=(255,255,0), thick=2) -> np.ndarray:
    rgb = np.dstack([u8_dapi]*3)
    bnd = find_boundaries(nuc_lab, mode="outer")
    if thick > 1:
        bnd = cv2.dilate(bnd.astype(np.uint8), np.ones((thick,thick), np.uint8), iterations=1).astype(bool)
    rgb[bnd] = color
    return rgb
