# main_h2ax_panel_fixed.py
# Panel: DAPI, P21, H2AX, SOX2
# - DAPI nuclei: 2D Cellpose on projection
# - H2AX foci: fast z-aware 2.5D (your foci_3d_checkpoint.py)
# - P21/SOX2: your vectorized 3D metrics
# - FIX: P21/SOX2 RP overlays ALWAYS use DAPI nuc_lab boundaries
# - FIX: saves a labeled 2x2 montage to verify channel order fast


# This is it man. Ran this the 09/01/2026 and it was sublime bro

from __future__ import annotations

from pathlib import Path
from datetime import datetime
from typing import Dict, Optional, List, Tuple

import numpy as np
import pandas as pd
import nd2
import tifffile as tiff
import imageio.v2 as iio
import torch
import cv2
import traceback
import csv

from skimage.io import imsave

from cellpose import models

# --- your modules ---
from dapi import segment_nuclei_2d, dapi_overlay, mask3d_slicewise as dapi_mask3d_slicewise
from p21 import p21_3d_metrics
from sox2rapiding import sox2_3d_metrics
from h2ax import detect_h2ax_foci_3d_with_optional_deconv
from helper import (
    filter_labels_by_area, ensure_dir, iter_stack_paths, norm_img, to_u8,
    _save_png, save_raw_channel, save_raw_bg_subtracted, project_from_czyx,
    load_stack_images_fullstack, make_preview_dirs, _mps_available,
    _save_channel_montage
)


# -------------------------------------------------------------------------
# 1) Settings
# -------------------------------------------------------------------------

INPUT_FOLDER = "/Volumes/PortableSSD/h2ax_images"     
BASE_OUT_DIR = "/Volumes/PortableSSD/h2ax_analysis"  

# Default assumed order (will be verified + montage saved)
CHANNELS_DEFAULT = {"DAPI": 0, "P21": 1, "SOX2": 2, "H2AX": 3}

PIXEL_SIZE_UM = 0.3234
Z_SIZE_UM     = 0.9

PROJECTIONS = ["max"]
PROJ_LABEL = {"max": "MIP", "mean": "AIP", "median": "MedIP"}

SAVE_PREVIEWS = True

# Saving 3D debug TIFF stacks is slow/huge — keep off unless needed
SAVE_3D_DEBUG_STACKS = False

# Trim repeated label volume by DAPI3D mask for speed + correctness of 3D intensity metrics
TRIM_LABELS_WITH_DAPI3D = True

# Cellpose
MODEL_TYPE   = "cyto3"
FLOW_THR     = -2
CELLPROB_THR = -2

# DAPI 2D post-filter (remove tiny dust labels after Cellpose)
DAPI2D_MIN_AREA_PX = 300      # try 300–800 (see note below)
DAPI2D_MAX_AREA_PX = None     # or e.g. 20000 if you want an upper bound

# H2AX foci (2.5D)
H2AX_FOCI = dict(
    mode="2p5d",
    deconv_H2AX=False,

    bg_sigma_xy=8.0,
    dog_sigma1_xy=0.8,
    dog_sigma2_xy=1.6,
    min_distance_px=2,
    boundary_exclude_px=1,

    mad_k_dog=6.0,
    mad_k_raw=6.0,

    min_dog_abs=0.0,
    min_raw_abs=0.0,

    max_foci_per_nucleus=50,
    save_debug=False,
)

# DAPI3D (for trimming labels in Z)
DAPI3D = dict(
    min_size=30,
    use_tophat=True,
    tophat_r=1,
    guide_pct=70,
)

# P21 / SOX2 metrics
P21_METRICS  = dict(norm_percentile=99.0, min_rel_intensity=0.15)
SOX2_METRICS = dict(norm_percentile=99.0, min_rel_intensity=0.15)

# Device
USE_GPU = False
USE_MPS = True


# -------------------------------------------------------------------------
# 2) Helpers (imported from helper.py)
# -------------------------------------------------------------------------

# All helper functions have been moved to helper.py
# See that file for:
# - filter_labels_by_area
# - ensure_dir
# - iter_stack_paths
# - norm_img
# - to_u8
# - _save_png
# - save_raw_channel
# - save_raw_bg_subtracted
# - project_from_czyx
# - load_stack_images_fullstack
# - make_preview_dirs
# - _mps_available
# - _save_channel_montage


# -------------------------------------------------------------------------
# 3) Main
# -------------------------------------------------------------------------

def main():
    # device + model
    if USE_GPU and torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using CUDA GPU for Cellpose.")
    elif USE_MPS and _mps_available():
        device = torch.device("mps")
        print("Using Apple MPS (Metal) for Cellpose.")
    else:
        device = torch.device("cpu")
        print("Using CPU for Cellpose.")

    cp_model = models.CellposeModel(device=device, model_type=MODEL_TYPE)

    run_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = Path(BASE_OUT_DIR) / f"Analysis_H2AX_{run_time}"
    ensure_dir(out_root)

    print(f"\nSelected projections: {PROJECTIONS}")
    print(f"Input folder: {INPUT_FOLDER}")
    print(f"Output root:  {out_root}")

    stack_paths = iter_stack_paths(INPUT_FOLDER)
    if not stack_paths:
        print(f"No ND2/TIFF files found in {INPUT_FOLDER}")
        return
    print(f"\nFound {len(stack_paths)} stack file(s).")

    preview_dirs = make_preview_dirs(out_root) if SAVE_PREVIEWS else None

    corrupted_files: list[dict] = []

    per_nuc_csv = out_root / "global_per_nucleus_all_markers_3D.csv"
    # Unified image-level CSV (match 53BP1 style)
    csv_path = out_root / "Results.csv"

    # init per-nucleus CSV (unchanged)
    pd.DataFrame(columns=[
        "filename", "image",
        "nucleus_id",
        "nucleus_voxels_3D",
        "H2AX_foci_count",
        "P21_mean_intensity_3D", "P21_max_intensity_3D", "P21_int_sum_3D", "P21_bright_voxels_3D", "P21_bright_fraction_3D",
        "SOX2_mean_intensity_3D", "SOX2_max_intensity_3D", "SOX2_int_sum_3D", "SOX2_bright_voxels_3D", "SOX2_bright_fraction_3D",
    ]).to_csv(per_nuc_csv, index=False)

    # image-level base columns 
    base_cols = [
        "filename", "image",
        "cell_count",            # number of segmented nuclei (2D)
        "foci_count",            # total foci detected (all nuclei)
        "DAPI_area_px_2D",
        "DAPI_area_um2",
        "DAPI_volume_vox_3D",
        "DAPI_volume_um3",
        "P21_mean_intensity_3D_meanAcrossNuclei",
        "SOX2_mean_intensity_3D_meanAcrossNuclei",
        "bad", "reason",
    ]

    pd.DataFrame(columns=base_cols).to_csv(csv_path, index=False)

    def append_row(row: dict):
        pd.DataFrame([row], columns=base_cols).to_csv(csv_path, mode="a", header=False, index=False)

    for stack_file in stack_paths:
        print(f"\n===== Processing stack: {stack_file.name} =====")

        try:
            stacks = load_stack_images_fullstack(stack_file)
        except ValueError as e:
            msg = str(e)
            if "Invalid ChunkMap signature" in msg:
                print(f"[WARN] Skipping corrupted ND2 file (Invalid ChunkMap): {stack_file}")
                corrupted_files.append({
                    "file": str(stack_file),
                    "error": msg,
                    "exception_type": type(e).__name__,
                    "traceback": traceback.format_exc(),
                })
                continue
            else:
                raise
        except Exception as e:
            print(f"[WARN] Skipping stack file due to unexpected error: {stack_file}")
            corrupted_files.append({
                "file": str(stack_file),
                "error": str(e),
                "exception_type": type(e).__name__,
                "traceback": traceback.format_exc(),
            })
            continue

        for idx, (img_name, arr_czyx) in enumerate(stacks, start=1):
            C, Z, Y, X = arr_czyx.shape
            print(f"--- Image [{idx}]: {img_name} | CZYX={arr_czyx.shape} ---")

            CHANNELS = dict(CHANNELS_DEFAULT)  # currently fixed; montage below lets you verify instantly

            if max(CHANNELS.values()) >= C:
                print("  >> Skipping: channel indices out of range.")
                append_row(dict(
                    filename=stack_file.name, image=img_name,
                    nuclei_n=None,
                    H2AX_foci_total=None,
                    H2AX_foci_per_nucleus_mean=None,
                    H2AX_foci_per_nucleus_median=None,
                    H2AX_pct_nuclei_pos=None,
                    DAPI_volume_vox_3D=None,
                    DAPI_volume_um3=None,
                    P21_mean_intensity_3D_meanAcrossNuclei=None,
                    SOX2_mean_intensity_3D_meanAcrossNuclei=None,
                    bad=True, reason="channel_out_of_range",
                ))
                continue

            try:
                dapi_zyx = arr_czyx[CHANNELS["DAPI"]].astype(np.float32, copy=False)
                p21_zyx  = arr_czyx[CHANNELS["P21"]].astype(np.float32, copy=False)
                h2ax_zyx = arr_czyx[CHANNELS["H2AX"]].astype(np.float32, copy=False)
                sox2_zyx = arr_czyx[CHANNELS["SOX2"]].astype(np.float32, copy=False)

                proj_mode  = PROJECTIONS[0]
                proj_label = PROJ_LABEL[proj_mode]
                arr_cyx = project_from_czyx(arr_czyx, proj_mode)

                dapi2 = arr_cyx[CHANNELS["DAPI"]]
                p212  = arr_cyx[CHANNELS["P21"]]
                h2ax2 = arr_cyx[CHANNELS["H2AX"]]
                sox22 = arr_cyx[CHANNELS["SOX2"]]

                u8_dapi = to_u8(dapi2)
                u8_p21  = to_u8(p212)
                u8_h2ax = to_u8(h2ax2)
                u8_sox2 = to_u8(sox22)

                if SAVE_PREVIEWS and preview_dirs is not None:
                    # raw projections (percentile-normalised, bright like 53BP1 pipeline)
                    save_raw_channel(dapi2, preview_dirs["dapi"]["raw"] / f"{img_name}_{proj_label}_DAPI_raw.png")
                    save_raw_channel(p212,  preview_dirs["p21"]["raw"]  / f"{img_name}_{proj_label}_P21_raw.png")
                    save_raw_channel(h2ax2, preview_dirs["h2ax"]["raw"] / f"{img_name}_{proj_label}_H2AX_raw.png")
                    save_raw_channel(sox22, preview_dirs["sox2"]["raw"] / f"{img_name}_{proj_label}_SOX2_raw.png")

                    # montage to verify channel order visually
                    _save_channel_montage(
                        preview_dirs["dapi"]["merged"] / f"{img_name}_{proj_label}_CHANNEL_MONTAGE.png",
                        {"DAPI": u8_dapi, "P21": u8_p21, "H2AX": u8_h2ax, "SOX2": u8_sox2},
                    )

                # 1) DAPI nuclei (2D)
                nuc_lab = segment_nuclei_2d(
                    u8_dapi,
                    cp_model=cp_model,
                    flow_thr=FLOW_THR,
                    cellprob_thr=CELLPROB_THR,
                ).astype(np.int32, copy=False)

                # remove tiny dust detections + relabel
                before = int(nuc_lab.max())
                nuc_lab = filter_labels_by_area(
                    nuc_lab,
                    min_area_px=int(DAPI2D_MIN_AREA_PX),
                    max_area_px=(int(DAPI2D_MAX_AREA_PX) if DAPI2D_MAX_AREA_PX is not None else None),
                )

                n_nuc = int(nuc_lab.max())
                removed = before - n_nuc
                print(f"    DAPI nuclei: {n_nuc} (removed {removed} small labels)")

                if n_nuc == 0:
                    raise RuntimeError("no_nuclei")

                if SAVE_PREVIEWS and preview_dirs is not None:
                    dapi_rp = dapi_overlay(u8_dapi, nuc_lab, color=(255, 255, 0), thick=2)
                    _save_png(preview_dirs["dapi"]["rp"] / f"{img_name}_{proj_label}_DAPI_nuclei_overlay.png", dapi_rp)

                    # FIX: P21 + SOX2 RP overlays always use THIS SAME nuc_lab
                    p21_rp = dapi_overlay(u8_p21, nuc_lab, color=(0, 255, 0), thick=2)
                    sox2_rp = dapi_overlay(u8_sox2, nuc_lab, color=(0, 255, 0), thick=2)
                    _save_png(preview_dirs["p21"]["rp"] / f"{img_name}_{proj_label}_P21_nuclei_overlay.png", p21_rp)
                    _save_png(preview_dirs["sox2"]["rp"] / f"{img_name}_{proj_label}_SOX2_nuclei_overlay.png", sox2_rp)

                # 2) DAPI3D + label volume (for 3D intensity metrics)
                nuc_union_2d = (nuc_lab > 0)

                if TRIM_LABELS_WITH_DAPI3D:
                    dapi_debug_dirs = preview_dirs["dapi"] if (SAVE_PREVIEWS and preview_dirs is not None and SAVE_3D_DEBUG_STACKS) else None
                    dapi3d = dapi_mask3d_slicewise(
                        dapi_zyx,
                        params=DAPI3D,
                        constrain_2d=nuc_union_2d,
                        debug_dirs=dapi_debug_dirs,
                        img_name=img_name if dapi_debug_dirs is not None else None,
                        proj_label=proj_label,
                    )
                else:
                    dapi3d = np.repeat(nuc_union_2d[None, ...], Z, axis=0)

                dapi_vox = int(dapi3d.sum())
                dapi_um3 = float(dapi_vox) * (PIXEL_SIZE_UM ** 2) * Z_SIZE_UM

                nuc_lab_zyx = np.repeat(nuc_lab.astype(np.uint16)[None, ...], Z, axis=0)
                nuc_lab_zyx[~dapi3d] = 0

                vox_counts = np.bincount(nuc_lab_zyx.ravel(), minlength=n_nuc + 1).astype(np.int64)

                # 3) H2AX foci (2.5D, fast)
                foci_centers, foci_mask_mip, per_nuc_counts, enh_mip = detect_h2ax_foci_3d_with_optional_deconv(
                    foci_raw_zyx=h2ax_zyx,
                    nuc_lab_zyx=nuc_lab,  # pass 2D; wrapper handles
                    params=H2AX_FOCI,
                    deconv_debug_dir=None,
                    img_name=img_name,
                    proj_label=proj_label,
                )
                h2ax_foci_total = int(len(foci_centers))

                if SAVE_PREVIEWS and preview_dirs is not None:
                    rp = np.dstack([u8_h2ax] * 3)
                    for (zc, yc, xc) in foci_centers:
                        yy, xx = int(round(yc)), int(round(xc))
                        if 0 <= yy < Y and 0 <= xx < X:
                            cv2.circle(rp, (xx, yy), 3, (0, 255, 0), 1, cv2.LINE_AA)

                    _save_png(preview_dirs["h2ax"]["rp"] / f"{img_name}_{proj_label}_H2AX_foci_rp.png", rp)

                    merged = np.dstack([u8_h2ax] * 3)
                    merged[foci_mask_mip] = (0, 255, 0)
                    _save_png(preview_dirs["h2ax"]["merged"] / f"{img_name}_{proj_label}_H2AX_foci_merged.png", merged)

                    enh = enh_mip.astype(np.float32, copy=False)
                    p_hi = float(np.percentile(enh, 99.5)) if np.any(enh > 0) else 1.0
                    enh_u8 = (np.clip(enh / (p_hi + 1e-8), 0, 1) * 255).astype(np.uint8)
                    # Place enhancement preview into the Tophat folder to match 53BP1 layout
                    _save_png(preview_dirs["h2ax"]["tophat"] / f"{img_name}_{proj_label}_H2AX_enh.png", enh_u8)
                    _save_png(preview_dirs["h2ax"]["mask"] / f"{img_name}_{proj_label}_H2AX_foci_mask.png",
                              (foci_mask_mip.astype(np.uint8) * 255))

                # foci counts per nucleus (vector)
                h2ax_counts = np.zeros((n_nuc + 1,), dtype=np.int32)
                for nid, cnt in per_nuc_counts.items():
                    nid = int(nid)
                    if 0 <= nid <= n_nuc:
                        h2ax_counts[nid] = int(cnt)

                # 4) P21 + SOX2 metrics (NO internal previews; we already make correct RP overlays)
                # Request P21/SOX2 overlay previews into their marker 'Merged' folder
                p21_df, _ = p21_3d_metrics(
                    nuc_labels_zyx=nuc_lab_zyx,
                    p21_zyx=p21_zyx,
                    px_um=PIXEL_SIZE_UM,
                    z_um=Z_SIZE_UM,
                    save_preview_to=(preview_dirs["p21"]["merged"] if preview_dirs is not None else None),
                    base_name=img_name,
                    preview_mode=proj_mode,
                    norm_percentile=float(P21_METRICS["norm_percentile"]),
                    min_rel_intensity=float(P21_METRICS["min_rel_intensity"]),
                )
                sox2_df, _ = sox2_3d_metrics(
                    nuc_labels_zyx=nuc_lab_zyx,
                    sox2_zyx=sox2_zyx,
                    px_um=PIXEL_SIZE_UM,
                    z_um=Z_SIZE_UM,
                    save_preview_to=(preview_dirs["sox2"]["merged"] if preview_dirs is not None else None),
                    base_name=img_name,
                    preview_mode=proj_mode,
                    norm_percentile=float(SOX2_METRICS["norm_percentile"]),
                    min_rel_intensity=float(SOX2_METRICS["min_rel_intensity"]),
                )

                # 5) Merge per-nucleus table (1..n_nuc)
                base = pd.DataFrame({"nucleus_id": np.arange(1, n_nuc + 1, dtype=np.int32)})
                base["filename"] = stack_file.name
                base["image"] = img_name
                base["nucleus_voxels_3D"] = vox_counts[1:n_nuc + 1].astype(np.int64)
                base["H2AX_foci_count"] = h2ax_counts[1:n_nuc + 1].astype(np.int32)

                if not p21_df.empty:
                    base = base.merge(
                        p21_df.rename(columns={"label": "nucleus_id"})[
                            ["nucleus_id", "P21_mean_intensity_3D", "P21_max_intensity_3D", "P21_int_sum_3D",
                             "P21_bright_voxels_3D", "P21_bright_fraction_3D"]
                        ],
                        on="nucleus_id", how="left"
                    )
                else:
                    base["P21_mean_intensity_3D"] = np.nan
                    base["P21_max_intensity_3D"] = np.nan
                    base["P21_int_sum_3D"] = np.nan
                    base["P21_bright_voxels_3D"] = np.nan
                    base["P21_bright_fraction_3D"] = np.nan

                if not sox2_df.empty:
                    base = base.merge(
                        sox2_df.rename(columns={"label": "nucleus_id"})[
                            ["nucleus_id", "SOX2_mean_intensity_3D", "SOX2_max_intensity_3D", "SOX2_int_sum_3D",
                             "SOX2_bright_voxels_3D", "SOX2_bright_fraction_3D"]
                        ],
                        on="nucleus_id", how="left"
                    )
                else:
                    base["SOX2_mean_intensity_3D"] = np.nan
                    base["SOX2_max_intensity_3D"] = np.nan
                    base["SOX2_int_sum_3D"] = np.nan
                    base["SOX2_bright_voxels_3D"] = np.nan
                    base["SOX2_bright_fraction_3D"] = np.nan

                base.to_csv(per_nuc_csv, mode="a", header=False, index=False)

                # 6) Image-level summary (aligned names)
                foci_per_nuc = base["H2AX_foci_count"].to_numpy()
                pct_pos = float((foci_per_nuc > 0).mean() * 100.0)

                nuc_union = (nuc_lab > 0)
                dapi_area_px_2d = int(nuc_union.sum())
                dapi_area_um2 = float(dapi_area_px_2d) * (PIXEL_SIZE_UM ** 2)

                img_row = dict(
                    filename=stack_file.name,
                    image=img_name,
                    cell_count=int(n_nuc),
                    foci_count=int(h2ax_foci_total),
                    DAPI_area_px_2D=dapi_area_px_2d,
                    DAPI_area_um2=dapi_area_um2,
                    DAPI_volume_vox_3D=int(dapi_vox),
                    DAPI_volume_um3=float(dapi_um3),
                    P21_mean_intensity_3D_meanAcrossNuclei=float(np.nanmean(base["P21_mean_intensity_3D"].to_numpy())),
                    SOX2_mean_intensity_3D_meanAcrossNuclei=float(np.nanmean(base["SOX2_mean_intensity_3D"].to_numpy())),
                    bad=False,
                    reason="",
                )
                append_row(img_row)

                print(
                    f"✓ {stack_file.name} | nuclei={n_nuc} | H2AX_foci={h2ax_foci_total} | %pos={pct_pos:.1f}"
                )

            except Exception as e:
                print(f"✗ {stack_file.name}: {e}")
                append_row(dict(
                    filename=stack_file.name,
                    image=img_name,
                    nuclei_n=None,
                    H2AX_foci_total=None,
                    H2AX_foci_per_nucleus_mean=None,
                    H2AX_foci_per_nucleus_median=None,
                    H2AX_pct_nuclei_pos=None,
                    DAPI_volume_vox_3D=None,
                    DAPI_volume_um3=None,
                    P21_mean_intensity_3D_meanAcrossNuclei=None,
                    SOX2_mean_intensity_3D_meanAcrossNuclei=None,
                    bad=True,
                    reason=str(e),
                ))

    if corrupted_files:
        log_path = out_root / "CORRUPTED_nd2_files.csv"
        with log_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["file", "error", "exception_type", "traceback"])
            writer.writeheader()
            writer.writerows(corrupted_files)

        print(f"\n[INFO] Skipped {len(corrupted_files)} corrupted ND2 file(s).")
        print(f"[INFO] Details written to: {log_path}")
    else:
        print("\n[INFO] No corrupted ND2 files detected.")

    print(f"\nDone.")
    print(f"Per-nucleus CSV: {per_nuc_csv}")
    print(f"Image-level CSV: {csv_path}")


if __name__ == "__main__":
    main()
