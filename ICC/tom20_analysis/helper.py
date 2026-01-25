"""Helper functions for main.py"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import imageio.v2 as iio
import torch
from readlif.reader import LifFile
import tifffile as tiff

from skimage.segmentation import find_boundaries
from skimage.color import label2rgb


def _init_cellpose_device() -> tuple[torch.device, str]:
    """Initialize Cellpose device (GPU, MPS, or CPU).
    
    Returns:
        device: PyTorch device object.
        name: Human-readable device name.
    """
    USE_GPU = False
    USE_MPS = True
    
    if USE_GPU and torch.cuda.is_available():
        return torch.device("cuda"), "CUDA GPU"
    
    if USE_MPS:
        try:
            if torch.backends.mps.is_available():
                return torch.device("mps"), "Apple MPS (Metal)"
        except Exception:
            pass
    
    return torch.device("cpu"), "CPU"


def ensure_dir(p: Path) -> None:
    """Create directory and parents if they don't exist."""
    p.mkdir(parents=True, exist_ok=True)


def iter_lif_paths(input_path: str | Path) -> list[Path]:
    """Get all LIF file paths from input directory or single file.
    
    Args:
        input_path: Directory or file path.
        
    Returns:
        Sorted list of LIF file paths.
        
    Raises:
        FileNotFoundError: If no .lif files found.
    """
    p = Path(input_path)
    if p.is_dir():
        return sorted(p.glob("*.lif"))
    if p.is_file() and p.suffix.lower() == ".lif":
        return [p]
    raise FileNotFoundError(f"No .lif found at: {input_path}")


def iter_tiff_paths(input_path: str | Path) -> list[Path]:
    """Get all TIFF file paths from input directory.
    
    Args:
        input_path: Directory containing TIFF files.
        
    Returns:
        Sorted list of TIFF file paths (.tif, .tiff).
        
    Raises:
        FileNotFoundError: If input is not a directory.
    """
    p = Path(input_path)
    if not p.is_dir():
        raise FileNotFoundError(f"TIFF_INPUT must be a directory: {input_path}")
    exts = {".tif", ".tiff"}
    return sorted([f for f in p.iterdir() if f.suffix.lower() in exts])


def norm_img(a: np.ndarray) -> np.ndarray:
    """Normalize image to [0, 1] using 1st and 99th percentiles.
    
    Args:
        a: Input array (any shape).
        
    Returns:
        Normalized array in [0, 1].
    """
    a = np.asarray(a, dtype=np.float32)
    p1, p99 = np.percentile(a, [1, 99])
    if not np.isfinite(p1) or not np.isfinite(p99) or p99 <= p1:
        lo, hi = float(a.min()), float(a.max())
        if hi <= lo:
            hi = lo + 1.0
    else:
        lo, hi = p1, p99
    return np.clip((a - lo) / (hi - lo + 1e-8), 0, 1)


def save_raw_channel(img2d: np.ndarray, outpath: Path) -> None:
    """Save 2D channel as normalized PNG.
    
    Args:
        img2d: 2D image array.
        outpath: Output PNG file path.
    """
    u8 = (norm_img(img2d) * 255.0 + 0.5).astype(np.uint8)
    iio.imwrite(outpath, u8, compress_level=4)


def save_boundaries_overlay(channel_img: np.ndarray, masks: np.ndarray, outpath: Path) -> None:
    """Save mask boundaries overlaid on channel image as PNG.
    
    Args:
        channel_img: 2D channel image.
        masks: 2D label map.
        outpath: Output PNG file path.
    """
    b = find_boundaries(masks, mode="outer")
    base = norm_img(channel_img)
    rgb = np.empty((base.shape[0], base.shape[1], 3), dtype=np.float32)
    rgb[..., 0] = base
    rgb[..., 1] = base
    rgb[..., 2] = base
    rgb[b] = (1.0, 0.0, 0.0)
    iio.imwrite(outpath, (rgb * 255.0 + 0.5).astype(np.uint8), compress_level=4)


def save_labels_overlay(channel_img: np.ndarray, masks: np.ndarray, outpath: Path) -> None:
    """Save label map overlaid on channel image as PNG.
    
    Args:
        channel_img: 2D channel image.
        masks: 2D label map.
        outpath: Output PNG file path.
    """
    overlay = label2rgb(masks, image=norm_img(channel_img), alpha=0.35, bg_label=0)
    iio.imwrite(outpath, (overlay * 255.0 + 0.5).astype(np.uint8), compress_level=4)


def _read_plane(img, z: int, t: int, c: int) -> np.ndarray:
    mosaic_positions = getattr(img, "mosaic_position", None)
    num_tiles = len(mosaic_positions) if mosaic_positions is not None else 1

    def fetch_tile(m):
        pil = img.get_frame(z=z, t=t, c=c, m=m)
        arr = np.asarray(pil)
        return np.array(arr, copy=True)

    if num_tiles <= 1:
        return fetch_tile(0)

    tile0 = fetch_tile(0)
    th, tw = tile0.shape[:2]
    pos = np.array([(p[2], p[3]) for p in mosaic_positions], dtype=np.float32)
    minx, miny = pos.min(axis=0)
    pos -= (minx, miny)
    maxx = (pos[:, 0] + tw).max()
    maxy = (pos[:, 1] + th).max()
    H = int(np.ceil(maxy))
    W = int(np.ceil(maxx))
    canvas = np.zeros((H, W), dtype=tile0.dtype)
    for m, (px, py) in enumerate(pos):
        x = int(px + 0.5)
        y = int(py + 0.5)
        tile = tile0 if m == 0 else fetch_tile(m)
        canvas[y: y + tile.shape[0], x: x + tile.shape[1]] = tile
    return canvas


def project_from_czyx(arr_czyx: np.ndarray, mode: str) -> np.ndarray:
    """Project 3D multichannel volume to 2D.
    
    Args:
        arr_czyx: Input array (C, Z, Y, X).
        mode: Projection mode ('max', 'mean', or 'median').
        
    Returns:
        Projected array (C, Y, X).
        
    Raises:
        ValueError: If mode is not recognized.
    """
    mode = mode.lower()
    if mode == "max":
        proj = arr_czyx.max(axis=1)
        return proj.astype(arr_czyx.dtype, copy=False)
    elif mode == "mean":
        return arr_czyx.mean(axis=1, dtype=np.float32)
    elif mode == "median":
        return np.median(arr_czyx, axis=1).astype(np.float32, copy=False)
    else:
        raise ValueError(f"Unknown projection mode: {mode}")


def load_lif_images_fullstack(lif_path: Path) -> list[tuple[str, np.ndarray]]:
    """Load all images from LIF file as CZYX stacks.
    
    Args:
        lif_path: Path to LIF file.
        
    Returns:
        List of (image_name, czyx_array) tuples.
    """
    lif = LifFile(str(lif_path))
    out = []
    for idx, img in enumerate(lif.get_iter_image(), start=1):
        nz = max(1, int(getattr(img, "nz", 1) or 1))
        nt = max(1, int(getattr(img, "nt", 1) or 1))
        t = 0 if nt > 0 else 0
        ch_stacks = []
        for c in range(img.channels):
            z_slices = [_read_plane(img, z=z, t=t, c=c) for z in range(nz)]
            z_stack = np.stack(z_slices, axis=0)
            ch_stacks.append(z_stack)
        arr_czyx = np.stack(ch_stacks, axis=0)  # C,Z,Y,X
        out.append((img.name, arr_czyx))
        print(f"[{idx}] Loaded {img.name}. Shape CZYX={arr_czyx.shape}")
    return out


def load_tiff_images_fullstack(tiff_path: Path) -> list[tuple[str, np.ndarray]]:
    """Load TIFF stack and return as CZYX array.
    
    Handles 5D (T,Z,C,Y,X) and 4D (Z,C,Y,X) or (C,Z,Y,X) images.
    For 5D, uses first time point (t=0).
    
    Args:
        tiff_path: Path to TIFF file.
        
    Returns:
        List with single (name, czyx_array) tuple.
        
    Raises:
        ValueError: If dimensions cannot be inferred.
    """
    arr = tiff.imread(str(tiff_path))
    arr = np.asarray(arr)

    if arr.ndim == 5:
        # Assume ImageJ hyperstack: (T, Z, C, Y, X)
        T, Z, C, Y, X = arr.shape
        if T > 1:
            print(f"[WARN] {tiff_path.name}: T={T} > 1, using first time point (t=0).")
        arr_t0 = arr[0]          # (Z, C, Y, X)
        # Reorder to (C, Z, Y, X)
        arr_czyx = np.transpose(arr_t0, (1, 0, 2, 3))

    elif arr.ndim == 4:
        # Ambiguous: could be (Z, C, Y, X) or (C, Z, Y, X)
        Z0, Z1, Y, X = arr.shape
        if Z0 in (3, 4) and Z1 > 4:
            # (C, Z, Y, X)
            arr_czyx = arr
        elif Z1 in (3, 4) and Z0 > 4:
            # (Z, C, Y, X) -> (C, Z, Y, X)
            arr_czyx = np.transpose(arr, (1, 0, 2, 3))
        else:
            raise ValueError(
                f"Cannot infer C/Z axes for TIFF {tiff_path.name} with shape {arr.shape}. "
                "Expected something like (T,Z,C,Y,X) or (Z,C,Y,X) or (C,Z,Y,X)."
            )
    else:
        raise ValueError(
            f"TIFF {tiff_path.name} has unsupported ndim={arr.ndim}, shape={arr.shape}. "
            "Expect 4D or 5D stacks."
        )

    print(f"Loaded TIFF {tiff_path.name}. Shape CZYX={arr_czyx.shape}")
    return [(tiff_path.stem, arr_czyx)]
