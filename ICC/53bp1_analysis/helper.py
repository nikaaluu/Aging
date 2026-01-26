
from datetime import datetime
from pathlib import Path
import numpy as np
import imageio.v2 as iio
from skimage.io import imsave
import nd2
import tifffile as tiff

def get_current_time():
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def iter_stack_paths(input_path: str | Path) -> list[Path]:
    """
    Return all ND2 (and optionally TIFF) files in a directory.
    """
    p = Path(input_path)
    if not p.is_dir():
        raise FileNotFoundError(f"INPUT_FOLDER must be a directory: {input_path}")

    exts = {".nd2", ".tif", ".tiff"}
    print(f"Searching for ND2/TIFF files in: {input_path} with extensions: {exts}")
    files = sorted([f for f in p.iterdir() if f.suffix.lower() in exts])
    print(f"Found {len(files)} files.")
    return files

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

    return {
        "dapi":   _mkdirs("dapi"),
        "foci":   _mkdirs("53bp1"),
        "nestin": _mkdirs("nestin"),
    }

def load_stack_images_fullstack(stack_path: Path) -> list[tuple[str, np.ndarray]]:
    """
    Read ND2 or TIFF and return [(name, CZYX array)].
    """
    suffix = stack_path.suffix.lower()

    if suffix == ".nd2":
        with nd2.ND2File(str(stack_path)) as f:
            arr = f.asarray()
    else:
        arr = tiff.imread(str(stack_path))

    arr = np.asarray(arr)

    if arr.ndim == 5:
        # assume (T, Z, C, Y, X)
        T, Z, C, Y, X = arr.shape
        if T > 1:
            print(f"[WARN] {stack_path.name}: T={T} > 1, using t=0.")
        arr_t0 = arr[0]  # (Z, C, Y, X)
        arr_czyx = np.transpose(arr_t0, (1, 0, 2, 3))  # (C, Z, Y, X)

    elif arr.ndim == 4:
        s0, s1, s2, s3 = arr.shape
        if s0 <= 4 and s1 > 4:
            # (C, Z, Y, X)
            arr_czyx = arr
        elif s1 <= 4 and s0 > 4:
            # (Z, C, Y, X) -> (C, Z, Y, X)
            arr_czyx = np.transpose(arr, (1, 0, 2, 3))
        elif s3 <= 4:
            # (Z, Y, X, C) -> (C, Z, Y, X)
            Z, Y, X, C = arr.shape
            arr_czyx = np.transpose(arr, (3, 0, 1, 2))
        else:
            raise ValueError(
                f"Cannot infer C/Z axes for stack {stack_path.name} with shape {arr.shape}."
            )

    elif arr.ndim == 3:
        # (Z, Y, X): single-channel stack
        Z, Y, X = arr.shape
        arr_czyx = arr[None, ...]  # (1, Z, Y, X)

    else:
        raise ValueError(
            f"Stack {stack_path.name} has unsupported ndim={arr.ndim}, shape={arr.shape}."
        )

    print(f"Loaded stack {stack_path.name}. Shape CZYX={arr_czyx.shape}")
    return [(stack_path.stem, arr_czyx)]

def project_from_czyx(arr_czyx: np.ndarray, mode: str) -> np.ndarray:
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


def save_raw_channel(img2d: np.ndarray, outpath: Path):
    u8 = (norm_img(img2d) * 255.0 + 0.5).astype(np.uint8)
    iio.imwrite(outpath, u8, compress_level=4)


def save_png(path: Path, img: np.ndarray):
    img = img.astype(np.uint8, copy=False)
    imsave(str(path), img, check_contrast=False)