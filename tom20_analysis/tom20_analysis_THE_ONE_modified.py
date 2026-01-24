# tom20_analysis.py

# Trying to keep the other batvhes analysis untouched, so mainly trying to fix the issue with that damn batch

# This works, and lowkey looks better the body and perimeter
# BUT ITS TOOOO RESTRICTIVE ON THE MASK SIZE

# USED TO BE COPY 3

"""
TOM20-specific analysis:
- strict 3D TOM20 mask
- 3D skeletonization
- 3D graph / voxel metrics
- 2D/3D previews + storyboard
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import imageio.v2 as iio
from tifffile import imwrite as tiff_imwrite

from scipy.ndimage import (
    gaussian_filter,
    binary_dilation,
    binary_erosion,
    convolve,
    zoom,
    distance_transform_edt,
)
from skimage.filters import threshold_otsu, sato
from skimage.morphology import (
    remove_small_objects,
    binary_opening,
    binary_closing,
    ball,
    thin,
    white_tophat,
)
from skimage.measure import label, regionprops
from skimage.segmentation import find_boundaries
from skimage.color import label2rgb

from PIL import Image, ImageDraw


# Optional 3D graph
try:
    import skan
    from skan import Skeleton, summarize

    SKAN_AVAILABLE = True
except Exception:
    SKAN_AVAILABLE = False


# -------------------------------------------------------------------------
# Global-ish parameters (can also be passed in from main if you prefer)
# -------------------------------------------------------------------------

STRICT_MIN_SIZE_3D = 500
TOPHAT_RADIUS_3D = 3
HYST_LOW_REL_3D = 0.75
HYST_HIGH_REL_3D = 1.04
RIDGE_MODE_3D = "3d"  # {"none","2d","3d-fast","3d"}
SIGMAS_3D = (1,)
MIN_ANISOTROPY3D = 0.40
MAX_DOT_VOL_VOX = 800

# Robust guard (body fraction control)
ROBUST_GUARD = True
MAX_BODY_FRACTION = 0.20     # 20% of voxels max
MIN_BODY_FRACTION = 0.0002   # 0.02% min
ROBUST_K = 3.0
MAX_RESCUE_STEPS = 6
RESCUE_SCALE_UP = 1.15
RESCUE_SCALE_DN = 0.90

# -------------------------------------------------------------------------
# Small helpers (gray normalization, projection, storyboard)
# -------------------------------------------------------------------------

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


def _to_u8_gray(a: np.ndarray) -> np.ndarray:
    return (norm_img(a) * 255.0 + 0.5).astype(np.uint8)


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


def _overlay_bool_on_gray(gray: np.ndarray, mask: np.ndarray, color=(255, 0, 0)) -> np.ndarray:
    base = _to_u8_gray(gray)
    rgb = np.stack([base, base, base], axis=-1)
    rgb[mask.astype(bool)] = color
    return rgb


def _storyboard(panels: list[np.ndarray], titles: list[str], outpath: Path, cols=5):
    proc = []
    maxH = max(p.shape[0] for p in panels)
    maxW = max(p.shape[1] for p in panels)
    for p in panels:
        if p.ndim == 2:
            p = np.stack([p, p, p], axis=-1)
        padH = maxH - p.shape[0]
        padW = maxW - p.shape[1]
        p = np.pad(
            p,
            ((0, padH), (0, padW), (0, 0)),
            mode="constant",
            constant_values=0,
        )
        proc.append(p.astype(np.uint8))

    rows = int(np.ceil(len(proc) / cols))
    tile_h = maxH + 24
    tile_w = maxW
    canvas = Image.new("RGB", (cols * tile_w, rows * tile_h), (0, 0, 0))
    for i, (img, title) in enumerate(zip(proc, titles)):
        r = i // cols
        c = i % cols
        tile = Image.fromarray(img)
        panel = Image.new("RGB", (tile_w, tile_h), (0, 0, 0))
        panel.paste(tile, (0, 24))
        ImageDraw.Draw(panel).text((6, 4), title, fill=(255, 255, 255))
        canvas.paste(panel, (c * tile_w, r * tile_h))
    canvas.save(outpath)


# -------------------------------------------------------------------------
# Skeletonization + strict 3D TOM20 mask
# -------------------------------------------------------------------------

def skeletonize_3d_safe(vol: np.ndarray) -> np.ndarray:
    """
    3D skeletonization via skimage.morphology.skeletonize (lee) / 2D fallback.
    """
    from skimage.morphology import skeletonize as skel

    vol = vol.astype(bool, copy=False)
    if vol.ndim == 3:
        print("Using 3D skeletonization (Lee).")
        return skel(vol, method="lee")
    elif vol.ndim == 2:
        print("Using 2D skeletonization (Zhang).")
        return skel(vol, method="zhang")
    else:
        raise ValueError(f"Unsupported ndim={vol.ndim}")


def _shape_filter_3d(mask3d: np.ndarray) -> np.ndarray:
    """
    OG strict shape filter (matches monolithic script):
      - remove tiny blobs first (min_size ~ 800 voxels)
      - keep only elongated components with sufficient anisotropy
      - reject tiny spherical blobs (dots)
    """
    # OG min_size was effectively ~800
    mask3d = remove_small_objects(mask3d, min_size=800)
    lab = label(mask3d)
    keep = np.zeros_like(mask3d, dtype=bool)

    for r in regionprops(lab):
        vol = r.area
        if vol < STRICT_MIN_SIZE_3D:
            continue

        try:
            vals = np.sort(np.array(r.inertia_tensor_eigvals, dtype=float))
            aniso = 1.0 - (vals[0] / (vals[-1] + 1e-8))
        except Exception:
            aniso = 0.0

        is_tube = (aniso >= MIN_ANISOTROPY3D)
        is_tiny_sphere = (vol <= MAX_DOT_VOL_VOX) and (aniso < 0.15)

        if is_tube and not is_tiny_sphere:
            keep[lab == r.label] = True

    return keep

def conservative_tom20_mask_3d(tom20_zyx: np.ndarray, return_debug: bool = False):
    """
    OG strict TOM20 mask with robust guard:

      - white tophat + Gaussian smoothing
      - 3D/2D tubeness (Sato)
      - hysteresis thresholding around a base threshold
      - morphology + strict shape filtering
      - robust guard that ensures the body fraction stays in a sane range
        by adjusting the threshold up/down if necessary.

    This matches the behaviour of the monolithic script.
    """
    from skimage.morphology import white_tophat
    from scipy.ndimage import zoom

    # --- pre-filtering ---
    vol = tom20_zyx.astype(np.float32, copy=False)
    vol = white_tophat(vol, footprint=ball(TOPHAT_RADIUS_3D))
    vol = gaussian_filter(vol, sigma=0.7)

    # --- ridge (tubeness) enhancement ---
    if RIDGE_MODE_3D == "none":
        enh = vol
        tub3d = None
    elif RIDGE_MODE_3D == "2d":
        tub_slices = [
            sato(vol[z], sigmas=SIGMAS_3D, black_ridges=False)
            for z in range(vol.shape[0])
        ]
        tub3d = np.stack(tub_slices, axis=0)
        tub3d = tub3d / (tub3d.max() + 1e-8)
        enh = vol * (0.4 + 0.6 * tub3d)
    elif RIDGE_MODE_3D == "3d-fast":
        DOWNSAMPLE_3D = (1, 2, 2)
        small = zoom(vol, zoom=tuple(1.0 / np.array(DOWNSAMPLE_3D)), order=1)
        tub_small = sato(small, sigmas=SIGMAS_3D, black_ridges=False)
        tub3d = zoom(tub_small, zoom=DOWNSAMPLE_3D, order=1)
        tub3d = tub3d / (tub3d.max() + 1e-8)
        enh = vol * (0.4 + 0.6 * tub3d)
    else:
        tub3d = sato(vol, sigmas=SIGMAS_3D, black_ridges=False)
        tub3d = tub3d / (tub3d.max() + 1e-8)
        enh = vol * (0.4 + 0.6 * tub3d)

    # --- helper to build mask from a scalar threshold ---
    def _build_mask(thr):
        low, high = HYST_LOW_REL_3D * thr, HYST_HIGH_REL_3D * thr
        seeds = (enh >= high)
        mask = seeds | ((enh >= low) & binary_dilation(seeds, iterations=1))
        mask = binary_opening(mask, footprint=np.ones((3, 3, 3), np.uint8))
        mask = remove_small_objects(mask, min_size=STRICT_MIN_SIZE_3D)
        mask = binary_closing(mask, footprint=ball(1))
        mask = _shape_filter_3d(mask)
        return mask

    # --- 1) ORIGINAL OTSU THRESHOLD ---
    try:
        otsu_thr = float(threshold_otsu(enh))
    except Exception:
        otsu_thr = float(np.percentile(enh, 99))

    mask0 = _build_mask(otsu_thr)
    frac0 = float(mask0.sum()) / max(mask0.size, 1)

    # Fast path: keep exactly as before if in sane range or guard disabled
    if (not ROBUST_GUARD) or (MIN_BODY_FRACTION <= frac0 <= MAX_BODY_FRACTION):
        dbg = {
            "enh": enh,
            "tubeness": tub3d,
            "mask_pre_shape": mask0.copy(),
            "mode": "original",
            "thr_used": otsu_thr,
            "thr_base": otsu_thr,
            "thr_init_otsu": otsu_thr,
            "thr_init_robust": np.nan,
            "body_fraction": frac0,
        }
        return (mask0, dbg) if return_debug else mask0

    # --- 2) RESCUE: use robust threshold & adjust to body fraction range ---
    med = float(np.median(enh))
    mad = float(np.median(np.abs(enh - med))) + 1e-6
    robust_thr = med + ROBUST_K * 1.4826 * mad
    base_thr = max(robust_thr, otsu_thr)

    thr_used = base_thr
    mask = _build_mask(thr_used)
    frac = float(mask.sum()) / max(mask.size, 1)

    steps = 0
    while frac > MAX_BODY_FRACTION and steps < MAX_RESCUE_STEPS:
        thr_used *= RESCUE_SCALE_UP
        mask = _build_mask(thr_used)
        frac = float(mask.sum()) / mask.size
        steps += 1

    steps = 0
    while frac < MIN_BODY_FRACTION and steps < MAX_RESCUE_STEPS:
        thr_used *= RESCUE_SCALE_DN
        mask = _build_mask(thr_used)
        frac = float(mask.sum()) / mask.size
        steps += 1

    dbg = {
        "enh": enh,
        "tubeness": tub3d,
        "mask_pre_shape": mask.copy(),
        "mode": "rescue",
        "thr_used": thr_used,
        "thr_base": base_thr,
        "thr_init_otsu": otsu_thr,
        "thr_init_robust": robust_thr,
        "body_fraction": frac,
    }

    return (mask, dbg) if return_debug else mask

# -------------------------------------------------------------------------
# Mito metrics + previews
# -------------------------------------------------------------------------

def save_and_analyze_mito_metrics(
    mask3d: np.ndarray,
    skel3d: np.ndarray,
    raw2d: np.ndarray,
    out_dir: Path,
    base_name: str,
    pixel_size_um: float,
    z_size_um: float,
    preview_label: str = "MedIP",
) -> dict:
    """
    - 3D voxel metrics
    - 3D graph metrics (Skan if available)
    - 2D storyboard around body/perimeter/skeleton
    - saves CSVs + TIFF stacks
    """
    mask3d = mask3d > 0
    skel3d = skel3d > 0

    mito_skel_px = int(skel3d.sum())
    mito_body_px = int(mask3d.sum())
    labeled = label(mask3d)
    mito_body_count = int(labeled.max() if labeled.size else 0)

    try:
        eroded = binary_erosion(mask3d, structure=np.ones((3, 3, 3)), iterations=1)
        surface_vox = mask3d & ~eroded
        mito_perim_px = int(surface_vox.sum())
    except Exception:
        mito_perim_px = 0

    node_count = link_count = endpoints = junctions = np.nan
    total_length_um = mean_edge_len_um = np.nan
    lengths_um = None

    if SKAN_AVAILABLE:
        try:
            spacing = (z_size_um, pixel_size_um, pixel_size_um)
            S = Skeleton(skel3d.astype(bool, copy=False), spacing=spacing)
            df_edges = summarize(S, separator="_")

            length_col = next(
                (c for c in df_edges.columns if "distance" in c.lower() or "length" in c.lower()),
                None,
            )
            if length_col is not None:
                lengths_um = df_edges[length_col].astype(float).to_numpy()
            else:
                step_um = (2 * pixel_size_um + z_size_um) / 3.0
                lengths_um = np.full(len(df_edges), step_um, dtype=float)

            def _pick(*cands):
                for c in cands:
                    if c in df_edges.columns:
                        return c
                return None

            src_col = _pick("node_id_src", "node-id-src", "node_src", "src")
            dst_col = _pick("node_id_dst", "node-id-dst", "node_dst", "dst")

            if src_col is not None and dst_col is not None and len(df_edges):
                src = df_edges[src_col].to_numpy()
                dst = df_edges[dst_col].to_numpy()
                nodes_all = np.concatenate([src, dst])
                try:
                    nodes_all = nodes_all.astype(int, copy=False)
                except Exception:
                    nodes_all, _ = pd.factorize(nodes_all)
                max_id = int(np.max(nodes_all)) if nodes_all.size else -1
                deg = np.bincount(nodes_all, minlength=max_id + 1)

                link_count = int(len(df_edges))
                endpoints = int(np.sum(deg == 1))
                junctions = int(np.sum(deg >= 3))
                node_count = endpoints + junctions

                total_length_um = float(np.nansum(lengths_um))
                mean_edge_len_um = float(total_length_um / link_count) if link_count else 0.0
            else:
                link_count = int(len(df_edges))
                total_length_um = float(np.nansum(lengths_um))
                mean_edge_len_um = float(total_length_um / link_count) if link_count else 0.0

            if lengths_um is not None:
                pd.DataFrame({"length_um": lengths_um}).to_csv(
                    out_dir / f"{base_name}_3D_graph_edges.csv", index=False
                )
        except Exception as e:
            print(f"[WARN] Graph analysis failed: {e}")

    # Fallback if graph failed
    if np.isnan(node_count) or np.isnan(link_count):
        kernel = np.ones((3, 3, 3), dtype=np.uint8)
        kernel[1, 1, 1] = 0
        neigh = convolve(skel3d.astype(np.uint8), kernel, mode="constant", cval=0)
        deg_at_vox = neigh * skel3d.astype(np.uint8)

        endpoints = int((deg_at_vox == 1).sum())
        junctions = int((deg_at_vox >= 3).sum())
        node_count = endpoints + junctions

        try:
            nodes_mask = (deg_at_vox == 1) | (deg_at_vox >= 3)
            links_only = skel3d & ~nodes_mask
            lab_links = label(links_only)
            link_count = int(lab_links.max())
        except Exception:
            link_count = 0

    metrics = {
        "MitoSkelPixels": mito_skel_px,
        "MitoPerimVoxels3D": mito_perim_px,
        "MitoBodyPixels": mito_body_px,
        "MitoBodyCount": mito_body_count,
        "NodeCount_3D": int(node_count) if not np.isnan(node_count) else 0,
        "LinkCount_3D": int(link_count) if not np.isnan(link_count) else 0,
        "Endpoints_3D": int(endpoints) if not np.isnan(endpoints) else 0,
        "Junctions_3D": int(junctions) if not np.isnan(junctions) else 0,
        "TotalLength_um": float(total_length_um) if not np.isnan(total_length_um) else 0.0,
        "MeanEdgeLength_um": float(mean_edge_len_um) if not np.isnan(mean_edge_len_um) else 0.0,
    }
    pd.DataFrame([metrics]).to_csv(
        out_dir / f"{base_name}_mito_metrics_3D.csv", index=False
    )

    # 2D previews and storyboard
    try:
        body2d = mask3d.max(axis=0).astype(bool)
        skel2d = skel3d.max(axis=0).astype(bool)
        perim_mask = find_boundaries(body2d, mode="outer")

        mito_body_img = (body2d.astype(np.uint8) * 255)
        mito_perim_img = (perim_mask.astype(np.uint8) * 255)

        if raw2d is not None:
            base_gray = _to_u8_gray(raw2d)
            overlay = np.stack([base_gray, base_gray, base_gray], axis=-1)
        else:
            overlay = np.stack([body2d.astype(np.uint8) * 255] * 3, axis=-1)
        overlay[skel2d] = (0, 255, 0)

        mito_skel_img = np.stack(
            [
                np.zeros_like(skel2d, np.uint8),
                np.zeros_like(skel2d, np.uint8),
                skel2d.astype(np.uint8) * 255,
            ],
            axis=-1,
        )

        over_perim = np.zeros_like(mito_skel_img)
        over_perim[perim_mask] = (255, 0, 0)
        over_perim[skel2d] = (0, 255, 255)

        over_body = np.zeros_like(mito_skel_img)
        over_body[body2d] = (255, 0, 0)
        over_body[skel2d] = (0, 255, 255)

        panels = [
            mito_body_img,
            mito_perim_img,
            overlay,
            mito_skel_img,
            over_perim,
            over_body,
        ]
        titles = [
            "MitoBodyPixels",
            "MitoPerimPixels",
            "Overlay",
            "MitoSkelPixels",
            "MitoSkelOverPerim",
            "MitoSkelOverBody",
        ]
        _storyboard(
            panels,
            titles,
            out_dir / f"{base_name}_Mito_storyboard.png",
            cols=3,
        )
    except Exception as e:
        print(f"[WARN] Could not generate Mito storyboard: {e}")

    # Save 3D stacks used for metrics
    try:
        tiff_imwrite(
            str(out_dir / f"{base_name}_TOM20_3D_MASK_USED_FOR_METRICS.tif"),
            (mask3d.astype(np.uint8) * 255),
            imagej=True,
            metadata={"spacing": z_size_um, "unit": "um"},
        )
        tiff_imwrite(
            str(out_dir / f"{base_name}_TOM20_3D_SKEL_USED_FOR_METRICS.tif"),
            (skel3d.astype(np.uint8) * 255),
            imagej=True,
            metadata={"spacing": z_size_um, "unit": "um"},
        )
    except Exception as e:
        print(f"[WARN] Could not write 3D metric stacks: {e}")

    metrics.update(
        {
            "MaskVoxels3D": int(mask3d.sum()),
            "SkelVoxels3D": int(skel3d.sum()),
            "MaskBodyFraction": float(mask3d.sum() / mask3d.size),
        }
    )
    return metrics

def export_3d_preview(
    tom20_zyx: np.ndarray,
    bin3d: np.ndarray,
    skel3d: np.ndarray,
    debug: dict,
    pixel_size_um: float,
    z_size_um: float,
    out_dir: Path,
    base_name: str,
    projection_label: str,
    projection_mode: str = "median",
    do_graph: bool = True,
):
    """
    Full TOM20 storyboard similar to your original script,
    but with 3D node classification (endpoints/junctions) projected to 2D.
    """
    mode = projection_mode.lower()
    label_txt = projection_label

    # --- 2D base images ---
    raw2d = {
        "max": tom20_zyx.max(0),
        "mean": tom20_zyx.mean(0),
        "median": np.median(tom20_zyx, 0).astype(np.float32),
    }[mode]

    enh2d = {
        "max": debug["enh"].max(0),
        "mean": debug["enh"].mean(0),
        "median": np.median(debug["enh"], 0).astype(np.float32),
    }[mode]

    pre2d = _project_binary_zyx(debug["mask_pre_shape"], mode)
    mask2d = _project_binary_zyx(bin3d, mode)

    # --- 3D → 2D skeleton + node classification ---
    if skel3d is not None and skel3d.any():
        skel3d_bool = skel3d.astype(bool, copy=False)

        # 3D neighbours (26-connectivity, center removed)
        kernel3d = np.ones((3, 3, 3), dtype=np.uint8)
        kernel3d[1, 1, 1] = 0
        neigh3d = convolve(skel3d_bool.astype(np.uint8), kernel3d, mode="constant", cval=0)

        endpoints_3d = skel3d_bool & (neigh3d == 1)
        junctions_3d = skel3d_bool & (neigh3d >= 3)
        edges_3d = skel3d_bool
        # 2D projection for drawing
        skel2d = _project_binary_zyx(edges_3d, "max").astype(bool)
        endpoints_mask = endpoints_3d.max(axis=0).astype(bool)
        junctions_mask = junctions_3d.max(axis=0).astype(bool)
    else:
        skel3d_bool = np.zeros_like(bin3d, dtype=bool)
        endpoints_3d = np.zeros_like(bin3d, dtype=bool)
        junctions_3d = np.zeros_like(bin3d, dtype=bool)
        skel2d = np.zeros_like(mask2d, dtype=bool)
        endpoints_mask = np.zeros_like(mask2d, dtype=bool)
        junctions_mask = np.zeros_like(mask2d, dtype=bool)

    # thin & clip to mask
    skel2d = thin(skel2d)
    skel2d = skel2d & mask2d
    endpoints_mask &= skel2d
    junctions_mask &= skel2d

    # --- Core single-panel PNGs (like before) ---
    iio.imwrite(
        out_dir / f"{base_name}_TOM20_{label_txt}_raw.png",
        _to_u8_gray(raw2d),
        compress_level=4,
    )
    iio.imwrite(
        out_dir / f"{base_name}_TOM20_{label_txt}_enhanced.png",
        _to_u8_gray(enh2d),
        compress_level=4,
    )
    iio.imwrite(
        out_dir / f"{base_name}_TOM20_{label_txt}_mask_pre_shape.png",
        (pre2d.astype(np.uint8) * 255),
        compress_level=4,
    )
    iio.imwrite(
        out_dir / f"{base_name}_TOM20_{label_txt}_mask_final.png",
        (mask2d.astype(np.uint8) * 255),
        compress_level=4,
    )
    iio.imwrite(
        out_dir / f"{base_name}_TOM20_{label_txt}_skeleton.png",
        (skel2d.astype(np.uint8) * 255),
        compress_level=4,
    )
    iio.imwrite(
        out_dir / f"{base_name}_TOM20_{label_txt}_overlay_skel_on_raw.png",
        _overlay_bool_on_gray(raw2d, skel2d, (255, 0, 0)),
        compress_level=4,
    )

    if do_graph:
        # ===========================
        # OG big storyboard w/ nodes
        # ===========================
        base_gray = _to_u8_gray(raw2d)
        rgb_edges = np.stack([base_gray, base_gray, base_gray], axis=-1)
        rgb_edges[skel2d] = (255, 0, 255)  # magenta edges

        # Debug masks
        iio.imwrite(
            out_dir / f"{base_name}_DEBUG_skel2d.png",
            (skel2d.astype(np.uint8) * 255),
            compress_level=4,
        )
        iio.imwrite(
            out_dir / f"{base_name}_DEBUG_endpoints_mask.png",
            (endpoints_mask.astype(np.uint8) * 255),
            compress_level=4,
        )
        iio.imwrite(
            out_dir / f"{base_name}_DEBUG_junctions_mask.png",
            (junctions_mask.astype(np.uint8) * 255),
            compress_level=4,
        )

        perim_mask = find_boundaries(mask2d, mode="outer")

        def dot_centroids(rgb_img: np.ndarray, bool_mask: np.ndarray, color):
            lab = label(bool_mask.astype(np.uint8))
            out = rgb_img.copy()
            for r in regionprops(lab):
                cy, cx = r.centroid
                y, x = int(round(cy)), int(round(cx))
                y0, y1 = max(0, y - 2), min(out.shape[0], y + 3)
                x0, x1 = max(0, x - 2), min(out.shape[1], x + 3)
                out[y0:y1, x0:x1] = color
            return out

        # basic node overlays
        graph_junctions = dot_centroids(rgb_edges, junctions_mask, (0, 255, 0))
        graph_endpoints = dot_centroids(rgb_edges, endpoints_mask, (0, 0, 255))
        graph_all_nodes = dot_centroids(
            dot_centroids(rgb_edges, junctions_mask, (0, 255, 0)),
            endpoints_mask,
            (0, 0, 255),
        )

        # edges + nodes over body/perimeter
        edges_over_body = np.zeros_like(rgb_edges)
        edges_over_body[mask2d] = (255, 0, 0)
        edges_over_body[skel2d] = (255, 255, 255)

        edges_over_perim = np.zeros_like(rgb_edges)
        edges_over_perim[perim_mask] = (255, 0, 0)
        edges_over_perim[skel2d] = (255, 255, 255)

        links_over_body = np.zeros_like(rgb_edges)
        links_over_body[mask2d] = (255, 0, 0)
        links_over_body[skel2d] = (255, 255, 255)

        junctions_over_body = dot_centroids(edges_over_body, junctions_mask, (0, 255, 0))
        endpoints_over_body = dot_centroids(edges_over_body, endpoints_mask, (0, 0, 255))
        both_over_body = dot_centroids(
            dot_centroids(edges_over_body, junctions_mask, (0, 255, 0)),
            endpoints_mask,
            (0, 0, 255),
        )

        junctions_over_perim = dot_centroids(
            edges_over_perim, junctions_mask, (0, 255, 0)
        )
        endpoints_over_perim = dot_centroids(
            edges_over_perim, endpoints_mask, (0, 0, 255)
        )
        both_over_perim = dot_centroids(
            dot_centroids(edges_over_perim, junctions_mask, (0, 255, 0)),
            endpoints_mask,
            (0, 0, 255),
        )

        # nodes-only overlays (body/perim/raw)
        junctions_on_body = np.zeros_like(rgb_edges)
        junctions_on_body[mask2d] = (255, 0, 0)
        junctions_on_body = dot_centroids(junctions_on_body, junctions_mask, (0, 255, 0))

        endpoints_on_body = np.zeros_like(rgb_edges)
        endpoints_on_body[mask2d] = (255, 0, 0)
        endpoints_on_body = dot_centroids(endpoints_on_body, endpoints_mask, (0, 0, 255))

        both_on_body = dot_centroids(
            dot_centroids(
                np.zeros_like(rgb_edges)
                + (mask2d[..., None] * np.array([255, 0, 0], dtype=np.uint8)),
                junctions_mask,
                (0, 255, 0),
            ),
            endpoints_mask,
            (0, 0, 255),
        )

        junctions_on_perim = np.zeros_like(rgb_edges)
        junctions_on_perim[perim_mask] = (255, 0, 0)
        junctions_on_perim = dot_centroids(
            junctions_on_perim, junctions_mask, (0, 255, 0)
        )

        endpoints_on_perim = np.zeros_like(rgb_edges)
        endpoints_on_perim[perim_mask] = (255, 0, 0)
        endpoints_on_perim = dot_centroids(
            endpoints_on_perim, endpoints_mask, (0, 0, 255)
        )

        both_on_perim = dot_centroids(
            dot_centroids(
                np.zeros_like(rgb_edges)
                + (perim_mask[..., None] * np.array([255, 0, 0], dtype=np.uint8)),
                junctions_mask,
                (0, 255, 0),
            ),
            endpoints_mask,
            (0, 0, 255),
        )

        raw_rgb = np.stack([base_gray, base_gray, base_gray], axis=-1)
        junctions_on_raw = dot_centroids(raw_rgb, junctions_mask, (0, 255, 0))
        endpoints_on_raw = dot_centroids(raw_rgb, endpoints_mask, (0, 0, 255))
        both_on_raw = dot_centroids(
            dot_centroids(raw_rgb, junctions_mask, (0, 255, 0)),
            endpoints_mask,
            (0, 0, 255),
        )

        # Full storyboard panels (OG style)
        panels = [
            _to_u8_gray(raw2d),
            _to_u8_gray(enh2d),
            (pre2d.astype(np.uint8) * 255),
            (mask2d.astype(np.uint8) * 255),
            _overlay_bool_on_gray(raw2d, skel2d, (255, 0, 0)),
            rgb_edges,
            links_over_body,
            graph_junctions,
            graph_endpoints,
            graph_all_nodes,
            junctions_over_body,
            endpoints_over_body,
            both_over_body,
            junctions_over_perim,
            endpoints_over_perim,
            both_over_perim,
            junctions_on_body,
            endpoints_on_body,
            both_on_body,
            junctions_on_perim,
            endpoints_on_perim,
            both_on_perim,
            junctions_on_raw,
            endpoints_on_raw,
            both_on_raw,
        ]
        titles = [
            "Raw TOM20 " + label_txt,
            "Enhanced (tubeness-blend)",
            "Mask (pre shape filter)",
            "Mask (final)",
            "Skeleton on raw",
            "Graph edges only",
            "Links over body",
            "Graph junctions",
            "Graph endpoints",
            "Graph junctions+endpoints",
            "Junctions+Edges over body",
            "Endpoints+Edges over body",
            "Both (junctions+endpoints) over body",
            "Junctions+Edges over perimeter",
            "Endpoints+Edges over perimeter",
            "Both (junctions+endpoints) over perimeter",
            "Junctions only on body",
            "Endpoints only on body",
            "Both (junctions+endpoints) on body",
            "Junctions only on perimeter",
            "Endpoints only on perimeter",
            "Both (junctions+endpoints) on perimeter",
            "Junctions only on raw",
            "Endpoints only on raw",
            "Both (junctions+endpoints) on raw",
        ]

        # Big storyboard
        _storyboard(
            panels,
            titles,
            out_dir / f"{base_name}_TOM20_{label_txt}_storyboard.png",
        )

        # Save each panel individually
        for panel, title in zip(panels, titles):
            safe_title = (
                title.lower()
                .replace(" ", "_")
                .replace("+", "plus")
                .replace("-", "_")
            )
            out_path = out_dir / f"{base_name}_TOM20_{label_txt}_{safe_title}.png"
            p = panel
            if p.ndim == 2:
                p = np.stack([p, p, p], axis=-1)
            iio.imwrite(out_path, p.astype(np.uint8), compress_level=4)

    # --- 3D stacks (mask / skel / tubeness / coloured graph) ---
    try:
        if "tubeness" in debug and debug["tubeness"] is not None:
            tiff_imwrite(
                str(out_dir / f"{base_name}_TOM20_3D_tubeness_stack.tif"),
                _to_u8_gray(debug["tubeness"]),
                imagej=True,
                metadata={"spacing": z_size_um, "unit": "um"},
            )

        if "enh" in debug:
            tiff_imwrite(
                str(out_dir / f"{base_name}_TOM20_3D_tubeness_enhanced_stack.tif"),
                _to_u8_gray(debug["enh"]),
                imagej=True,
                metadata={"spacing": z_size_um, "unit": "um"},
            )

        tiff_imwrite(
            str(out_dir / f"{base_name}_TOM20_3D_mask_stack.tif"),
            (bin3d.astype(np.uint8) * 255),
            imagej=True,
            metadata={"spacing": z_size_um, "unit": "um"},
        )

        if skel3d is not None and skel3d.sum() > 0:
            tiff_imwrite(
                str(out_dir / f"{base_name}_TOM20_3D_skeleton_stack.tif"),
                (skel3d_bool.astype(np.uint8) * 255),
                imagej=True,
                metadata={"spacing": z_size_um, "unit": "um"},
            )

        # 3D coloured graph: white edges, green junctions, blue endpoints
        rgb3d = np.zeros(bin3d.shape + (3,), dtype=np.uint8)
        rgb3d[skel3d_bool] = (255, 255, 255)      # edges
        rgb3d[junctions_3d] = (0, 255, 0)         # junctions
        rgb3d[endpoints_3d] = (0, 0, 255)         # endpoints

        tiff_imwrite(
            str(out_dir / f"{base_name}_TOM20_3D_graph_coloured.tif"),
            rgb3d,
            imagej=True,
            metadata={"spacing": z_size_um, "unit": "um"},
        )

        # 3D binary stacks: endpoints and junctions alone
        tiff_imwrite(
            str(out_dir / f"{base_name}_TOM20_3D_endpoints_stack.tif"),
            (endpoints_3d.astype(np.uint8) * 255),
            imagej=True,
            metadata={"spacing": z_size_um, "unit": "um"},
        )
        tiff_imwrite(
            str(out_dir / f"{base_name}_TOM20_3D_junctions_stack.tif"),
            (junctions_3d.astype(np.uint8) * 255),
            imagej=True,
            metadata={"spacing": z_size_um, "unit": "um"},
        )

        # 3D nodes-only coloured (no edges, just bright nodes)
        rgb_nodes_3d = np.zeros(bin3d.shape + (3,), dtype=np.uint8)
        rgb_nodes_3d[junctions_3d] = (0, 255, 0)
        rgb_nodes_3d[endpoints_3d] = (0, 0, 255)
        tiff_imwrite(
            str(out_dir / f"{base_name}_TOM20_3D_nodes_only_coloured.tif"),
            rgb_nodes_3d,
            imagej=True,
            metadata={"spacing": z_size_um, "unit": "um"},
        )

    except Exception as e:
        print(f"[WARN] Could not write 3D TIFF stacks: {e}")

# -------------------------------------------------------------------------
# High-level wrapper called from main
# -------------------------------------------------------------------------

def analyze_tom20_3d(
    tom20_zyx: np.ndarray,
    out_dir: Path,
    base_name: str,
    pixel_size_um: float,
    z_size_um: float,
    nuclei_mask_zyx: Optional[np.ndarray] = None,   # NEW (bool ZYX or YX)
    projection_label: str = "MedIP",
    projection_mode: str = "median",
    export_previews: bool = True,
) -> tuple[dict, np.ndarray, np.ndarray, dict, np.ndarray]:
    """
    High-level TOM20 pipeline, to be called from main.
    Returns:
      metrics, mask3d, skel3d, debug_dict, mask2d (projected mask)
    """
    mask3d, dbg = conservative_tom20_mask_3d(tom20_zyx, return_debug=True)

    skel3d = skeletonize_3d_safe(mask3d)

    raw2d_for_overlays = {
        "max": tom20_zyx.max(0),
        "mean": tom20_zyx.mean(0),
        "median": np.median(tom20_zyx, axis=0).astype(np.float32),
    }[projection_mode.lower()]

    metrics = save_and_analyze_mito_metrics(
        mask3d=mask3d,
        skel3d=skel3d,
        raw2d=raw2d_for_overlays,
        out_dir=out_dir,
        base_name=base_name,
        pixel_size_um=pixel_size_um,
        z_size_um=z_size_um,
        preview_label=projection_label,
    )

    if export_previews:
        export_3d_preview(
            tom20_zyx=tom20_zyx,
            bin3d=mask3d,
            skel3d=skel3d,
            debug=dbg,
            pixel_size_um=pixel_size_um,
            z_size_um=z_size_um,
            out_dir=out_dir,
            base_name=base_name,
            projection_label=projection_label,
            projection_mode=projection_mode,
        )

    mask2d = _project_binary_zyx(mask3d, projection_mode)
    return metrics, mask3d, skel3d, dbg, mask2d
