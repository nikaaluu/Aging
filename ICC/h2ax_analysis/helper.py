"""Helper functions for main.py"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import cv2
import torch
import nd2
import tifffile as tiff
import imageio.v2 as iio

from skimage.io import imsave


def filter_labels_by_area(
    lab: np.ndarray,
    min_area_px: int = 0,
    max_area_px: Optional[int] = None,
) -> np.ndarray:
    """
    Remove labeled objects outside [min_area_px, max_area_px] (area in pixels),
    then relabel to 1..N. Background stays 0.

    Fast: uses bincount; no skimage dependency.
    """
    if lab is None:
        return lab
    lab = np.asarray(lab)
    if lab.size == 0:
        return lab

    n = int(lab.max())
    if n == 0:
        return lab

    areas = np.bincount(lab.ravel(), minlength=n + 1)  # areas[0] is background
    keep = np.ones(n + 1, dtype=bool)
    keep[0] = False
    if min_area_px and min_area_px > 0:
        keep &= (areas >= int(min_area_px))
    if max_area_px is not None:
        keep &= (areas <= int(max_area_px))

    # Map old labels -> new compact labels
    mapping = np.zeros(n + 1, dtype=np.int32)
    new_id = 0
    for old_id in range(1, n + 1):
        if keep[old_id]:
            new_id += 1
            mapping[old_id] = new_id

    return mapping[lab]


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def iter_stack_paths(input_path: str | Path) -> list[Path]:
    p = Path(input_path)
    if not p.is_dir():
        raise FileNotFoundError(f"INPUT_FOLDER must be a directory: {input_path}")
    exts = {".nd2", ".tif", ".tiff"}
    return sorted([f for f in p.iterdir() if f.suffix.lower() in exts])


def norm_img(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    p1, p99 = np.percentile(a, [1, 99])
    if not np.isfinite(p1) or not np.isfinite(p99) or p99 <= p1:
        lo, hi = float(a.min()), float(a.max())
        if hi <= lo:
            hi = lo + 1.0
    else:
        lo, hi = float(p1), float(p99)
    return np.clip((a - lo) / (hi - lo + 1e-8), 0, 1)


def to_u8(a: np.ndarray) -> np.ndarray:
    # match your style: cv2 normalize to 0..255
    return cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def _save_png(path: Path, img: np.ndarray):
    img = img.astype(np.uint8, copy=False)
    imsave(str(path), img, check_contrast=False)


def save_raw_channel(img2d: np.ndarray, outpath: Path):
    """Percentile-based normalization then write uint8 PNG (matches main_17122025)."""
    u8 = (norm_img(img2d) * 255.0 + 0.5).astype(np.uint8)
    iio.imwrite(outpath, u8, compress_level=4)


def save_raw_bg_subtracted(img2d: np.ndarray, outpath: Path, bg_sigma: float = 8.0, clahe: bool = False):
    """Subtract broad background (Gaussian) slice-wise then save percentile-normalised uint8.

    This matches the foci pipelines which use bg subtraction before building MIPs.
    """
    # compute background by gaussian blur
    imgf = img2d.astype(np.float32, copy=False)
    k = int(np.ceil(float(bg_sigma) * 6.0))
    if k < 3:
        k = 3
    if k % 2 == 0:
        k += 1
    bg = cv2.GaussianBlur(imgf, (k, k), sigmaX=float(bg_sigma), sigmaY=float(bg_sigma), borderType=cv2.BORDER_REPLICATE)
    sub = imgf - bg
    sub[sub < 0] = 0.0

    # optional CLAHE (ImageJ-like local contrast) - applied on uint8
    if clahe:
        u8 = (np.clip(sub / (np.percentile(sub, 99.0) + 1e-8), 0, 1) * 255.0 + 0.5).astype(np.uint8)
        clahe_op = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        u8 = clahe_op.apply(u8)
        iio.imwrite(outpath, u8, compress_level=4)
        return

    # otherwise percentile-normalise the background-subtracted image
    u8 = (norm_img(sub) * 255.0 + 0.5).astype(np.uint8)
    iio.imwrite(outpath, u8, compress_level=4)


def project_from_czyx(arr_czyx: np.ndarray, mode: str) -> np.ndarray:
    mode = mode.lower()
    if mode == "max":
        return arr_czyx.max(axis=1).astype(arr_czyx.dtype, copy=False)  # (C,Y,X)
    if mode == "mean":
        return arr_czyx.mean(axis=1, dtype=np.float32)
    if mode == "median":
        return np.median(arr_czyx, axis=1).astype(np.float32, copy=False)
    raise ValueError(f"Unknown projection mode: {mode}")


def load_stack_images_fullstack(stack_path: Path) -> list[tuple[str, np.ndarray]]:
    suffix = stack_path.suffix.lower()
    if suffix == ".nd2":
        with nd2.ND2File(str(stack_path)) as f:
            arr = f.asarray()
    else:
        arr = tiff.imread(str(stack_path))

    arr = np.asarray(arr)

    if arr.ndim == 5:
        # (T,Z,C,Y,X)
        T, Z, C, Y, X = arr.shape
        if T > 1:
            print(f"[WARN] {stack_path.name}: T={T} > 1, using t=0.")
        arr_t0 = arr[0]  # (Z,C,Y,X)
        arr_czyx = np.transpose(arr_t0, (1, 0, 2, 3))  # (C,Z,Y,X)

    elif arr.ndim == 4:
        s0, s1, s2, s3 = arr.shape
        if s0 <= 8 and s1 > 8:
            arr_czyx = arr
        elif s1 <= 8 and s0 > 8:
            arr_czyx = np.transpose(arr, (1, 0, 2, 3))
        elif s3 <= 8:
            Z, Y, X, C = arr.shape
            arr_czyx = np.transpose(arr, (3, 0, 1, 2))
        else:
            raise ValueError(f"Cannot infer C/Z axes for {stack_path.name} shape={arr.shape}")

    elif arr.ndim == 3:
        arr_czyx = arr[None, ...]
    else:
        raise ValueError(f"Unsupported ndim={arr.ndim} for {stack_path.name} shape={arr.shape}")

    print(f"Loaded stack {stack_path.name}. Shape CZYX={arr_czyx.shape}")
    return [(stack_path.stem, arr_czyx)]


def make_preview_dirs(root: Path) -> dict:
    def _mkdirs(name: str) -> dict:
        base = root / name
        d = {
            "raw":       base / "Raw",
            "tophat":    base / "Tophat",
            "threshold": base / "Threshold",
            "mask":      base / "Mask",
            "rp":        base / "Rp",
            "merged":    base / "Merged",
            "deconv":    base / "Deconv",
        }
        for p in d.values():
            ensure_dir(p)
        return d

    # Match the 53BP1 preview layout (Raw, Tophat, Threshold, Mask, Rp, Merged, Deconv)
    return {
        "dapi": _mkdirs("dapi"),
        "p21": _mkdirs("p21"),
        "h2ax": _mkdirs("h2ax"),
        "sox2": _mkdirs("sox2"),
    }


def _mps_available() -> bool:
    try:
        return torch.backends.mps.is_available()
    except Exception:
        return False


def _save_channel_montage(outpath: Path, imgs: Dict[str, np.ndarray]):
    """
    imgs: {"DAPI": u8, "P21": u8, "H2AX": u8, "SOX2": u8}
    """
    keys = ["DAPI", "P21", "H2AX", "SOX2"]
    tiles = []
    for k in keys:
        u8 = imgs[k]
        rgb = np.dstack([u8] * 3)
        cv2.putText(rgb, k, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(rgb)

    top = np.hstack([tiles[0], tiles[1]])
    bot = np.hstack([tiles[2], tiles[3]])
    grid = np.vstack([top, bot])
    _save_png(outpath, grid)
