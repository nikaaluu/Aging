import numpy as np
import cv2
from pathlib import Path
from typing import Tuple, Optional, Dict

import pandas as pd

from skimage.morphology import (
    remove_small_objects,
    white_tophat,
    disk,
    binary_closing,
    binary_dilation,
    binary_opening,
    remove_small_holes,
)

from scipy.ndimage import gaussian_filter
from skimage.filters import threshold_otsu, sato
from skimage.segmentation import find_boundaries
from skimage.measure import label
from tifffile import imwrite as tiff_imwrite
import imageio.v2 as iio

from PIL import Image, ImageDraw

from dapi import to_u8  # your existing helper

# Optional 3D graph (same pattern as TOM20)
try:
    import skan
    from skan import Skeleton, summarize

    SKAN_AVAILABLE = True
except Exception:
    SKAN_AVAILABLE = False


# -------------------------------------------------------------------------
# Shared helpers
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


def _overlay_boundary_on_gray(gray: np.ndarray, mask: np.ndarray, color=(0, 255, 255)) -> np.ndarray:
    base = _to_u8_gray(gray)
    rgb = np.stack([base, base, base], axis=-1)
    bnd = find_boundaries(mask.astype(bool), mode="outer")
    rgb[bnd] = color
    return rgb


def _storyboard(panels: list[np.ndarray], titles: list[str], outpath: Path, cols=4):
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


def skeletonize_3d_safe(vol: np.ndarray) -> np.ndarray:
    """
    3D skeletonization via skimage.morphology.skeletonize (lee / zhang).
    """
    from skimage.morphology import skeletonize as skel

    vol = vol.astype(bool, copy=False)
    if vol.ndim == 3:
        print("[Nestin] Using 3D skeletonization (Lee).")
        return skel(vol, method="lee")
    elif vol.ndim == 2:
        print("[Nestin] Using 2D skeletonization (Zhang).")
        return skel(vol, method="zhang")
    else:
        raise ValueError(f"Unsupported ndim={vol.ndim}")


# -------------------------------------------------------------------------
# SOX2-style intensity (p99-normalized) for Nestin
# -------------------------------------------------------------------------

def nestin_intensity_metrics(
    nestin_zyx: np.ndarray,
    mask3d: np.ndarray,
    nucleus_mask3d: np.ndarray,
    norm_percentile: float = 99.0,
    min_rel_intensity: float = 0.15,
) -> dict:
    """
    Intensity:
      1) reference p = percentile inside Nestin mask (TOTAL)
      2) normalize nest_norm = clip(nestin / p, 0..1)
      3) mean/max/sum + bright fraction for Total / InNucleus / Branch(outside nucleus)

    Returns intensity metrics in normalized units + reference p.
    """
    nest = np.asarray(nestin_zyx, dtype=np.float32)
    mask3d = mask3d.astype(bool, copy=False)
    nucleus_mask3d = nucleus_mask3d.astype(bool, copy=False)

    total_mask = mask3d
    in_nucleus = mask3d & nucleus_mask3d
    branch     = mask3d & (~nucleus_mask3d)

    vals = nest[total_mask]
    if vals.size > 0:
        p = float(np.percentile(vals, norm_percentile))
        if p <= 0:
            p = float(vals.max()) if vals.size else 1.0
    else:
        p = 1.0
    if p <= 0:
        p = 1.0

    nest_norm = np.clip(nest / p, 0.0, 1.0)

    def _one(m: np.ndarray, prefix: str) -> dict:
        n = int(m.sum())
        if n == 0:
            return {
                f"{prefix}_Nvox": 0,
                f"{prefix}_mean_norm": np.nan,
                f"{prefix}_max_norm": np.nan,
                f"{prefix}_sum_norm": 0.0,
                f"{prefix}_bright_voxels": 0,
                f"{prefix}_bright_fraction": np.nan,
            }
        x = nest_norm[m]
        meanv = float(np.mean(x))
        maxv  = float(np.max(x))
        sumv  = float(np.sum(x))

        bright = x >= float(min_rel_intensity)
        bright_n = int(np.count_nonzero(bright))
        bright_frac = float(bright_n / n) if n else np.nan

        return {
            f"{prefix}_Nvox": n,
            f"{prefix}_mean_norm": meanv,
            f"{prefix}_max_norm": maxv,
            f"{prefix}_sum_norm": sumv,
            f"{prefix}_bright_voxels": bright_n,
            f"{prefix}_bright_fraction": bright_frac,
        }

    out = {
        "Nestin_norm_percentile": float(norm_percentile),
        "Nestin_norm_value_p": float(p),
        "Nestin_min_rel_intensity": float(min_rel_intensity),
    }
    out.update(_one(total_mask, "NestinInt_Total"))
    out.update(_one(in_nucleus, "NestinInt_InNucleus"))
    out.update(_one(branch,     "NestinInt_Branch"))
    return out


# -------------------------------------------------------------------------
# Nestin mask helpers
# -------------------------------------------------------------------------

def sato_tubeness_u8(u8: np.uint8, sigmas=(1, 2, 3)) -> np.uint8:
    f = u8.astype(np.float32) / 255.0
    tub = sato(f, sigmas=sigmas, black_ridges=False)
    tub -= tub.min()
    if tub.max() > 0:
        tub /= tub.max()
    return (tub * 255).astype(np.uint8)


def nestin_mask_2d(u8_nest: np.uint8, params: dict):
    img = u8_nest.copy()

    if bool(params.get("clahe", True)):
        clahe = cv2.createCLAHE(
            clipLimit=float(params.get("clahe_clip", 2.0)),
            tileGridSize=tuple(params.get("clahe_grid", (8, 8))),
        )
        img = clahe.apply(img)

    tophat_r = int(params.get("tophat_r", 7))
    if tophat_r > 0:
        img = cv2.add(img, white_tophat(img, footprint=disk(tophat_r)).astype(np.uint8))

    f = img.astype(np.float32) / 255.0
    f = gaussian_filter(f, sigma=float(params.get("gauss_sigma", 1.0)))

    tub = sato(
        f,
        sigmas=params.get("sigmas", (1.0, 2.0, 3.0)),
        black_ridges=False,
    )
    tub = np.clip(tub, 0, None)
    tub = (tub - tub.min()) / (tub.max() - tub.min() + 1e-8)

    thr_mode = str(params.get("thr_mode", "otsu")).lower()
    if thr_mode == "otsu":
        thr = threshold_otsu(tub) * float(params.get("thr_scale", 1.15))
    elif thr_mode == "percentile":
        thr = np.percentile(tub, float(params.get("percentile", 99.0)))
    else:
        thr = np.percentile(tub, 99.0)

    bw = tub > thr

    bw = remove_small_objects(bw, min_size=int(params.get("min_size", 250)))
    bw = remove_small_holes(bw, area_threshold=int(params.get("hole_area", 64)))

    open_r  = int(params.get("open_r", 1))
    close_r = int(params.get("close_r", 2))
    if open_r > 0:
        bw = binary_opening(bw, footprint=disk(open_r))
    if close_r > 0:
        bw = binary_closing(bw, footprint=disk(close_r))

    gate_u8 = (tub * 255.0 + 0.5).astype(np.uint8)
    return bw.astype(bool), gate_u8, gate_u8


def mask3d_tubular_slicewise(stack_zyx: np.ndarray, params: dict) -> np.ndarray:
    Z, Y, X = stack_zyx.shape
    out = np.zeros((Z, Y, X), dtype=bool)
    for z in range(Z):
        u8 = to_u8(stack_zyx[z])
        m2d, _, _ = nestin_mask_2d(u8, params)
        out[z] = m2d
    return out


def nestin_2d_parts(
    u8_nest: np.ndarray,
    nuc_lab: np.ndarray,
    params: dict,
):
    nest2d_mask, gate_u8, tub_u8 = nestin_mask_2d(u8_nest, params)

    nucleus_dilate_px = int(params.get("nucleus_dilate_px", 4))
    nucleus_mask = binary_dilation(
        (nuc_lab > 0),
        footprint=np.ones((2 * nucleus_dilate_px + 1,) * 2, dtype=np.uint8),
    )

    nest2d_in_nucleus  = nest2d_mask & nucleus_mask
    nest2d_out_nucleus = nest2d_mask & (~nucleus_mask)

    return nest2d_mask, nest2d_in_nucleus, nest2d_out_nucleus, gate_u8, tub_u8


def nestin_overlay(u8_nest: np.ndarray, nest_mask: np.ndarray, nuc_lab: np.ndarray) -> np.ndarray:
    if u8_nest.ndim == 2:
        base = np.dstack([u8_nest] * 3)
    else:
        base = u8_nest.copy()

    bnd_n = find_boundaries(nest_mask, mode="outer")
    base[bnd_n] = (0, 255, 255)
    bnd_dapi = find_boundaries(nuc_lab, mode="outer")
    base[bnd_dapi] = (255, 255, 0)
    return base


# -------------------------------------------------------------------------
# Nestin 3D metrics + previews
# -------------------------------------------------------------------------

def save_and_analyze_nestin_metrics(
    mask3d: np.ndarray,
    skel3d: np.ndarray,
    nestin_zyx: np.ndarray,
    nucleus_mask3d: np.ndarray,
    out_dir: Path,
    base_name: str,
    pixel_size_um: float,
    z_size_um: float,
) -> Dict[str, float]:
    mask3d = mask3d.astype(bool, copy=False)
    skel3d = skel3d.astype(bool, copy=False)
    nucleus_mask3d = nucleus_mask3d.astype(bool, copy=False)

    # subfolders
    raw_dir    = out_dir / "Raw"
    mask_dir   = out_dir / "Mask"
    rp_dir     = out_dir / "Rp"
    merged_dir = out_dir / "Merged"
    for d in (raw_dir, mask_dir, rp_dir, merged_dir):
        d.mkdir(parents=True, exist_ok=True)

    nestin_body_px_total   = int(mask3d.sum())
    nestin_body_px_nucleus = int((mask3d & nucleus_mask3d).sum())
    nestin_body_px_branch  = int((mask3d & (~nucleus_mask3d)).sum())

    # --- intensity metrics (SOX2-style) ---
    intensity_metrics = nestin_intensity_metrics(
        nestin_zyx=nestin_zyx,
        mask3d=mask3d,
        nucleus_mask3d=nucleus_mask3d,
        norm_percentile=99.0,
        min_rel_intensity=0.15,
    )

    # surface voxels (approx perimeter in 3D)
    try:
        from scipy.ndimage import binary_erosion
        eroded = binary_erosion(mask3d, structure=np.ones((3, 3, 3)), iterations=1)
        surface_vox = mask3d & ~eroded
        nestin_perim_px = int(surface_vox.sum())
    except Exception:
        nestin_perim_px = 0

    # ---- graph metrics (optional) ----
    node_count = link_count = endpoints = junctions = np.nan
    total_length_um = mean_edge_len_um = np.nan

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

            link_count = int(len(df_edges))
            total_length_um = float(np.nansum(lengths_um))
            mean_edge_len_um = float(total_length_um / link_count) if link_count else 0.0

            # endpoints/junctions from degree if possible
            def _pick(*cands):
                for c in cands:
                    if c in df_edges.columns:
                        return c
                return None

            src_col = _pick("node_id_src", "node-id-src", "node_src", "src")
            dst_col = _pick("node_id_dst", "node-id-dst", "node_dst", "dst")

            if src_col is not None and dst_col is not None and link_count:
                src = df_edges[src_col].to_numpy()
                dst = df_edges[dst_col].to_numpy()
                nodes_all = np.concatenate([src, dst])
                try:
                    nodes_all = nodes_all.astype(int, copy=False)
                except Exception:
                    nodes_all, _ = pd.factorize(nodes_all)
                max_id = int(np.max(nodes_all)) if nodes_all.size else -1
                deg = np.bincount(nodes_all, minlength=max_id + 1)

                endpoints = int(np.sum(deg == 1))
                junctions = int(np.sum(deg >= 3))
                node_count = endpoints + junctions

            # edge lengths dump
            pd.DataFrame({"length_um": lengths_um}).to_csv(
                mask_dir / f"{base_name}_Nestin_3D_graph_edges.csv",
                index=False,
            )
        except Exception as e:
            print(f"[WARN] [Nestin] Graph analysis failed: {e}")

    # fallback node/link estimation if SKAN failed
    if np.isnan(link_count) or np.isnan(node_count):
        from scipy.ndimage import convolve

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

        if np.isnan(total_length_um):
            total_length_um = 0.0
        if np.isnan(mean_edge_len_um):
            mean_edge_len_um = 0.0

    # ---- FINAL metrics dict (always defined) ----
    metrics = {
        "NestinSkelPixels3D": int(skel3d.sum()),
        "NestinPerimVoxels3D": int(nestin_perim_px),
        "NestinBodyPixels3D_Total": int(nestin_body_px_total),
        "NestinBodyPixels3D_InNucleus": int(nestin_body_px_nucleus),
        "NestinBodyPixels3D_Branch": int(nestin_body_px_branch),
        "NestinNodeCount_3D": int(node_count) if np.isfinite(node_count) else 0,
        "NestinLinkCount_3D": int(link_count) if np.isfinite(link_count) else 0,
        "NestinEndpoints_3D": int(endpoints) if np.isfinite(endpoints) else 0,
        "NestinJunctions_3D": int(junctions) if np.isfinite(junctions) else 0,
        "NestinTotalLength_um": float(total_length_um) if np.isfinite(total_length_um) else 0.0,
        "NestinMeanEdgeLength_um": float(mean_edge_len_um) if np.isfinite(mean_edge_len_um) else 0.0,
    }
    metrics.update(intensity_metrics)

    # save per-image metrics CSV
    pd.DataFrame([metrics]).to_csv(
        mask_dir / f"{base_name}_Nestin_metrics_3D.csv",
        index=False,
    )

    # ---- 2D storyboard (projected body/perim/skeleton) ----
    try:
        body2d = mask3d.max(axis=0).astype(bool)
        skel2d = skel3d.max(axis=0).astype(bool)
        perim_mask = find_boundaries(body2d, mode="outer")

        nestin2d = np.median(nestin_zyx, axis=0).astype(np.float32)
        nestin_base = _to_u8_gray(nestin2d)

        nestin_body_img = (body2d.astype(np.uint8) * 255)
        nestin_perim_img = (perim_mask.astype(np.uint8) * 255)

        overlay = np.stack([nestin_base, nestin_base, nestin_base], axis=-1)
        overlay[skel2d] = (0, 255, 0)

        nestin_skel_img = np.stack(
            [
                np.zeros_like(skel2d, np.uint8),
                np.zeros_like(skel2d, np.uint8),
                skel2d.astype(np.uint8) * 255,
            ],
            axis=-1,
        )

        over_perim = np.zeros_like(nestin_skel_img)
        over_perim[perim_mask] = (255, 0, 0)
        over_perim[skel2d] = (0, 255, 255)

        over_body = np.zeros_like(nestin_skel_img)
        over_body[body2d] = (255, 0, 0)
        over_body[skel2d] = (0, 255, 255)

        panels = [
            nestin_body_img,
            nestin_perim_img,
            overlay,
            nestin_skel_img,
            over_perim,
            over_body,
        ]
        titles = [
            "NestinBodyPixels",
            "NestinPerimPixels",
            "OverlaySkelOnRaw",
            "NestinSkelPixels",
            "NestinSkelOverPerim",
            "NestinSkelOverBody",
        ]
        _storyboard(
            panels,
            titles,
            merged_dir / f"{base_name}_Nestin_storyboard.png",
            cols=3,
        )
    except Exception as e:
        print(f"[WARN] Could not generate Nestin storyboard: {e}")

    return metrics


def export_nestin_3d_stacks(
    mask3d: np.ndarray,
    skel3d: np.ndarray,
    nucleus_mask3d: np.ndarray,
    z_size_um: float,
    out_dir: Path,
    base_name: str,
):
    """
    Save 3D stacks under Mask/.
    """
    try:
        mask_dir = out_dir / "Mask"
        mask_dir.mkdir(parents=True, exist_ok=True)

        tiff_imwrite(
            str(mask_dir / f"{base_name}_NESTIN_3D_MASK_USED_FOR_METRICS.tif"),
            (mask3d.astype(np.uint8) * 255),
            imagej=True,
            metadata={"spacing": z_size_um, "unit": "um"},
        )
        tiff_imwrite(
            str(mask_dir / f"{base_name}_NUCLEUS_3D_MASK_USED_FOR_SPLITS.tif"),
            (nucleus_mask3d.astype(np.uint8) * 255),
            imagej=True,
            metadata={"spacing": z_size_um, "unit": "um"},
        )
        if skel3d is not None and skel3d.sum() > 0:
            tiff_imwrite(
                str(mask_dir / f"{base_name}_NESTIN_3D_SKEL_USED_FOR_METRICS.tif"),
                (skel3d.astype(np.uint8) * 255),
                imagej=True,
                metadata={"spacing": z_size_um, "unit": "um"},
            )
    except Exception as e:
        print(f"[WARN] Could not write Nestin 3D TIFF stacks: {e}")


# -------------------------------------------------------------------------
# High-level Nestin 3D wrapper
# -------------------------------------------------------------------------

def analyze_nestin_3d(
    nestin_zyx: np.ndarray,
    nuc_lab_zyx: np.ndarray,
    out_dir: Path,
    base_name: str,
    pixel_size_um: float,
    z_size_um: float,
    projection_mode: str = "median",
    params_2d: Optional[dict] = None,
    nucleus_dilate_px: int = 4,
    export_previews: bool = True,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      metrics, mask3d, skel3d, nucleus_mask3d
    """

    if params_2d is None:
        params_2d = {
            "clahe": True,
            "clahe_clip": 2.0,
            "tophat_r": 7,
            "gauss_sigma": 1.0,
            "sigmas": (1.0, 2.0, 3.0),
            "thr_mode": "otsu",
            "thr_scale": 1.15,
            "min_size": 250,
            "hole_area": 64,
            "open_r": 1,
            "close_r": 2,

            # skeleton cleanups
            "min_size_2d": 400,
            "hole_area_2d": 128,
            "open_r_2d": 1,
            "close_r_2d": 2,
            "skel_min_size": 30,
        }

    # keep this in params so nestin_2d_parts can use it too
    params_2d["nucleus_dilate_px"] = int(nucleus_dilate_px)

    # 1) 3D Nestin mask (slicewise)
    print("[Nestin] Building 3D mask slicewise using nestin_mask_2d...")
    mask3d = mask3d_tubular_slicewise(nestin_zyx, params_2d)

    # 2) Nucleus mask in 3D (dilate nuclei in XY only)
    print("[Nestin] Building 3D nucleus mask from nuclei labels...")
    nucleus_struct = np.ones((1, 2 * nucleus_dilate_px + 1, 2 * nucleus_dilate_px + 1), dtype=np.uint8)
    nucleus_mask3d = binary_dilation((nuc_lab_zyx > 0), footprint=nucleus_struct)

    # 3) Skeleton from Branch-only mask in 2D
    print("[Nestin] Building 2D skeleton from Branch-only mask (max-projection).")
    mask_for_skel3d = mask3d & (~nucleus_mask3d)

    mask2d_for_skel = _project_binary_zyx(mask_for_skel3d, mode="max").astype(bool)
    mask2d_for_skel = remove_small_objects(mask2d_for_skel, min_size=int(params_2d.get("min_size_2d", 400)))
    mask2d_for_skel = remove_small_holes(mask2d_for_skel, area_threshold=int(params_2d.get("hole_area_2d", 128)))
    mask2d_for_skel = binary_opening(mask2d_for_skel, footprint=disk(int(params_2d.get("open_r_2d", 1))))
    mask2d_for_skel = binary_closing(mask2d_for_skel, footprint=disk(int(params_2d.get("close_r_2d", 2))))

    skel2d = skeletonize_3d_safe(mask2d_for_skel)
    skel2d = remove_small_objects(skel2d.astype(bool), min_size=int(params_2d.get("skel_min_size", 30)))

    # embed skeleton into one Z slice (prevents inflated length)
    skel3d = np.zeros_like(mask3d, dtype=bool)
    skel3d[mask3d.shape[0] // 2] = skel2d

    # 4) Metrics + storyboard
    metrics = save_and_analyze_nestin_metrics(
        mask3d=mask3d,
        skel3d=skel3d,
        nestin_zyx=nestin_zyx,
        nucleus_mask3d=nucleus_mask3d,
        out_dir=out_dir,
        base_name=base_name,
        pixel_size_um=pixel_size_um,
        z_size_um=z_size_um,
    )

    # 5) Export previews
    if export_previews:
        export_nestin_3d_stacks(
            mask3d=mask3d,
            skel3d=skel3d,
            nucleus_mask3d=nucleus_mask3d,
            z_size_um=z_size_um,
            out_dir=out_dir,
            base_name=base_name,
        )

        mode = projection_mode.lower()
        raw2d = {
            "max": nestin_zyx.max(0),
            "mean": nestin_zyx.mean(0),
            "median": np.median(nestin_zyx, 0).astype(np.float32),
        }[mode]

        mask2d = _project_binary_zyx(mask3d, mode)
        skel2d = _project_binary_zyx(skel3d, "max")

        raw_dir  = out_dir / "Raw"
        mask_dir = out_dir / "Mask"
        rp_dir   = out_dir / "Rp"
        for d in (raw_dir, mask_dir, rp_dir):
            d.mkdir(parents=True, exist_ok=True)

        iio.imwrite(raw_dir / f"{base_name}_Nestin_{mode}_raw.png", _to_u8_gray(raw2d), compress_level=4)
        iio.imwrite(mask_dir / f"{base_name}_Nestin_{mode}_mask.png", (mask2d.astype(np.uint8) * 255), compress_level=4)
        iio.imwrite(mask_dir / f"{base_name}_Nestin_{mode}_skeleton.png", (skel2d.astype(np.uint8) * 255), compress_level=4)

        iio.imwrite(
            rp_dir / f"{base_name}_Nestin_{mode}_overlay_skel_on_raw.png",
            _overlay_bool_on_gray(raw2d, skel2d, (255, 0, 0)),
            compress_level=4,
        )
        iio.imwrite(
            rp_dir / f"{base_name}_Nestin_{mode}_overlay_mask_on_raw_NO_NUCLEI.png",
            _overlay_boundary_on_gray(raw2d, mask2d, color=(0, 255, 255)),
            compress_level=4,
        )

    return metrics, mask3d, skel3d, nucleus_mask3d
