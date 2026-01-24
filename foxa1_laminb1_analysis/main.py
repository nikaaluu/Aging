# main_sox2_foxa2_laminb1_nd2.py

from __future__ import annotations

import os
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple

try:
    Path.cwd()
except FileNotFoundError:
    try:
        os.chdir(Path(__file__).resolve().parent)
    except Exception:
        os.chdir(Path.home())

import numpy as np
import pandas as pd
import torch
import nd2
import imageio.v2 as iio
import csv
import traceback

from skimage.segmentation import find_boundaries
from skimage.measure import regionprops_table
from skimage.io import imsave

from cellpose import models

from dapi_1 import (
    segment_nuclei_2d,
    dapi_overlay,
)

from sox2rapiding import sox2_3d_metrics
from foxa2_3 import foxa2_3d_metrics

from laminb1_15122025_todoenuno_2_copy import run_laminb1_pipeline

from helper import (
    _mps_available,
    ensure_dir,
    iter_nd2_paths,
    norm_img,
    save_raw_channel,
    _save_png,
    project_from_czyx,
    load_nd2_images_fullstack,
    save_positive_overlay,
)

# -------------------------------------------------------------------------
# 1) Settings
# -------------------------------------------------------------------------

INPUT_FOLDER = "/Volumes/PortableSSD/foxa2_laminb1_images"
BASE_OUT_DIR = "/Volumes/PortableSSD/foxa2_laminb1_analysis_new"

CHANNELS: Dict[str, int] = {
    "DAPI":    0,
    "FOXA2":   1,
    "LAMINB1": 2,
    "SOX2":    3,
}

PIXEL_SIZE_UM = 0.3234
Z_SIZE_UM     = 0.9

PROJECTION_MODE = "max"
PROJ_LABEL = {"max": "MIP", "mean": "AIP", "median": "MedIP"}

SAVE_PREVIEWS = True

MODEL_TYPE   = "cyto3"
FLOW_THR     = -2
CELLPROB_THR = -2
MIN_NUCLEUS_AREA_2D = 120

PROCESS_SOX2_3D    = True
PROCESS_FOXA2_3D   = True
PROCESS_LAMINB1_3D = True

USE_GPU = False
USE_MPS = True


# FOXA2 tuning dict (kept as-is; your foxa2_3 may or may not use it)
FOXA2_MASK_TUNING = {
    "norm_lo_pct": 1,
    "norm_hi_pct": 99,
    "bg_sigma": 10,     # try 6–15
    "guide_pct": 97,    # try 95–99
    "min_size": 50,     # try 30–200
    "clear_border": False,
}

# -------------------------------------------------------------------------
# LaminB1 tunables (SINGLE source of truth; no duplication anywhere else)
# Robust classifier uses: boundary continuity + rim/core ratio + rim zscore
# -------------------------------------------------------------------------
"""
LAMINB1_PARAMS = dict(
    # geometry
    rim_band_px=3,
    core_gap_px=1,
    bg_dilate_iter=2,
    min_rim_voxels=25,
    min_boundary_px=30,

    # background thresholding + Z persistence
    thr_k_mad=3.0,          # higher => stricter threshold => tends to call more loss
    z_active_frac_min=0.25, # boundary pixel "active" if signal appears in >= this fraction of Z slices

    # gates (2-class only: healthy vs loss; no intermediate)
    present_cov_min=0.05,   # "lamina present" diagnostic gate
    boundary_cov_min=0.20,  # HEALTHY requires >= this fraction of boundary pixels active
    rim_ratio_min=1.15,     # HEALTHY requires rim/core >= this
    rim_zscore_min=2.0,     # HEALTHY requires (rim-bg)/sigma >= this

    # saving/debug
    save_raw_midZ=False,    # True -> saves a true raw mid-Z TIFF for LaminB1
)
"""

LAMINB1_PARAMS = dict(
    # annulus definition
    annulus_in_px=2,
    annulus_out_px=2,

    # local background ring
    bg_inner_px=6,
    bg_outer_px=20,

    # signal definition (z-score in annulus)
    z_thr_signal=3.0, # antes 3.0
    min_signal_pixels=8,

    # classification:
    class_strategy="fixed",       # "fixed" or "score_quantile" or "none"
    z_p90_min_healthy=5.0,        # intensity requirement
    thick_p90_min_um=0.45,        # thickness requirement

    # thickness mode (accurate)
    thickness_mode="roi_dt",
)

if USE_GPU and torch.cuda.is_available():
    device = torch.device("cuda")
    print("Using CUDA GPU for Cellpose.")
elif USE_MPS and _mps_available():
    device = torch.device("mps")
    print("Using Apple MPS (Metal) for Cellpose.")
else:
    device = torch.device("cpu")
    print("Using CPU for Cellpose.")

CELLPPOSE_MODEL = models.CellposeModel(device=device, model_type=MODEL_TYPE)


# -------------------------------------------------------------------------
# 2) Helpers (imported from helper.py)
# -------------------------------------------------------------------------

# All helper functions have been moved to helper.py
# See that file for:
# - _mps_available
# - ensure_dir
# - iter_nd2_paths
# - norm_img
# - save_raw_channel
# - _save_png
# - project_from_czyx
# - load_nd2_images_fullstack
# - save_positive_overlay


# -------------------------------------------------------------------------
# 3) Main pipeline
# -------------------------------------------------------------------------

def main():
    run_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = Path(BASE_OUT_DIR) / f"Analysis_SOX2_FOXA2_LAMINB1_ND2_{run_time}"
    ensure_dir(out_root)

    print(f"\nProjection mode: {PROJECTION_MODE}")
    print(f"Input folder: {INPUT_FOLDER}")
    print(f"Output root:  {out_root}")

    nd2_paths = iter_nd2_paths(INPUT_FOLDER)
    if not nd2_paths:
        print(f"No ND2 files found in {INPUT_FOLDER}")
        return
    print(f"\nFound {len(nd2_paths)} ND2 file(s).")

    summary_rows: List[dict] = []
    corrupted_files: List[dict] = []

    for nd2_file in nd2_paths:
        print(f"\n===== Processing ND2 file: {nd2_file.name} =====")

        try:
            stacks = load_nd2_images_fullstack(nd2_file)
        except ValueError as e:
            msg = str(e)
            if "Invalid ChunkMap signature" in msg:
                print(f"[WARN] Skipping corrupted ND2 file (Invalid ChunkMap): {nd2_file}")
                corrupted_files.append({
                    "file": str(nd2_file),
                    "error": msg,
                    "exception_type": type(e).__name__,
                    "traceback": traceback.format_exc(),
                })
                continue
            else:
                raise
        except Exception as e:
            print(f"[WARN] Skipping ND2 file due to unexpected error: {nd2_file}")
            corrupted_files.append({
                "file": str(nd2_file),
                "error": str(e),
                "exception_type": type(e).__name__,
                "traceback": traceback.format_exc(),
            })
            continue

        for idx, (img_name, arr_czyx) in enumerate(stacks, start=1):
            C, Z, Y, X = arr_czyx.shape
            print(f"--- Image [{idx}]: {img_name} | CZYX={arr_czyx.shape} ---")

            if max(CHANNELS.values()) >= C:
                print("  >> Skipping: channel indices out of range.")
                continue

            out_dir = out_root / nd2_file.stem
            ensure_dir(out_dir)

            dapi_zyx    = arr_czyx[CHANNELS["DAPI"]].astype(np.float32, copy=False)
            sox2_zyx    = arr_czyx[CHANNELS["SOX2"]].astype(np.float32, copy=False)
            foxa2_zyx   = arr_czyx[CHANNELS["FOXA2"]].astype(np.float32, copy=False)
            laminb1_zyx = arr_czyx[CHANNELS["LAMINB1"]].astype(np.float32, copy=False)

            arr_cyx = project_from_czyx(arr_czyx, PROJECTION_MODE)
            proj_label = PROJ_LABEL[PROJECTION_MODE]

            dapi_2d    = arr_cyx[CHANNELS["DAPI"]]
            sox2_2d    = arr_cyx[CHANNELS["SOX2"]]
            foxa2_2d   = arr_cyx[CHANNELS["FOXA2"]]
            laminb1_2d = arr_cyx[CHANNELS["LAMINB1"]]

            save_raw_channel(dapi_2d,    out_dir / f"{img_name}_{proj_label}_DAPI_raw.png")
            save_raw_channel(sox2_2d,    out_dir / f"{img_name}_{proj_label}_SOX2_raw.png")
            save_raw_channel(foxa2_2d,   out_dir / f"{img_name}_{proj_label}_FOXA2_raw.png")
            save_raw_channel(laminb1_2d, out_dir / f"{img_name}_{proj_label}_LAMINB1_raw.png")

            # --- DAPI nuclei ---
            u8_dapi = (norm_img(dapi_2d) * 255.0 + 0.5).astype(np.uint8)

            nuc_lab_2d = segment_nuclei_2d(
                u8_dapi,
                cp_model=CELLPPOSE_MODEL,
                flow_thr=FLOW_THR,
                cellprob_thr=CELLPROB_THR,
                min_area=MIN_NUCLEUS_AREA_2D,
            ).astype(np.int32)

            unique_labels = np.unique(nuc_lab_2d)
            unique_labels = unique_labels[unique_labels > 0]
            n_cells = unique_labels.size

            print(f"  DAPI nuclei (2D, after filtering): {n_cells}")
            if n_cells == 0:
                print("  [WARN] No nuclei segmented, skipping image.")
                continue

            nuc_labels_zyx = np.repeat(nuc_lab_2d[None, ...], Z, axis=0)

            if SAVE_PREVIEWS:
                dapi_ov = dapi_overlay(u8_dapi, nuc_lab_2d, color=(0, 0, 255), thick=2)
                _save_png(out_dir / f"{img_name}_{proj_label}_DAPI_3D_nuclei_overlay.png", dapi_ov)

            # --- per-nucleus geometry ---
            voxel_vol = (PIXEL_SIZE_UM ** 2) * Z_SIZE_UM
            props3d = regionprops_table(nuc_labels_zyx, properties=("label", "area", "bbox"))
            df_nuc3d = pd.DataFrame(props3d)
            df_nuc3d.rename(columns={"area": "nucleus_voxels"}, inplace=True)
            df_nuc3d["volume_um3"] = df_nuc3d["nucleus_voxels"] * voxel_vol
            df_nuc3d["voxel_volume_um3"] = voxel_vol

            df_nuc3d["z_min"] = df_nuc3d.pop("bbox-0")
            df_nuc3d["y_min"] = df_nuc3d.pop("bbox-1")
            df_nuc3d["x_min"] = df_nuc3d.pop("bbox-2")
            df_nuc3d["z_max"] = df_nuc3d.pop("bbox-3")
            df_nuc3d["y_max"] = df_nuc3d.pop("bbox-4")
            df_nuc3d["x_max"] = df_nuc3d.pop("bbox-5")

            df_nuc3d["lif_file"] = nd2_file.name
            df_nuc3d["image_name"] = img_name
            df_nuc3d["projection"] = proj_label

            per_marker_dfs: List[pd.DataFrame] = []
            marker_summaries: Dict[str, dict] = {}

            # --- SOX2 ---
            if PROCESS_SOX2_3D:
                print("  -> Computing SOX2 3D metrics...")
                df_sox2_3d, _ = sox2_3d_metrics(
                    nuc_labels_zyx=nuc_labels_zyx,
                    sox2_zyx=sox2_zyx,
                    px_um=PIXEL_SIZE_UM,
                    z_um=Z_SIZE_UM,
                    save_preview_to=out_dir if SAVE_PREVIEWS else None,
                    base_name=f"{img_name}_{proj_label}",
                    preview_mode=PROJECTION_MODE,
                )
                df_sox2_3d["lif_file"] = nd2_file.name
                df_sox2_3d["image_name"] = img_name
                df_sox2_3d["projection"] = proj_label
                df_sox2_3d.to_csv(out_dir / f"{img_name}_{proj_label}_SOX2_3D_metrics.csv", index=False)
                per_marker_dfs.append(df_sox2_3d)

            # --- FOXA2 ---
            if PROCESS_FOXA2_3D:
                print("  -> Computing FOXA2 3D metrics...")
                df_foxa2_3d, foxa2_summary = foxa2_3d_metrics(
                    nuc_labels_zyx=nuc_labels_zyx,
                    foxa2_zyx=foxa2_zyx,
                    px_um=PIXEL_SIZE_UM,
                    z_um=Z_SIZE_UM,
                    save_preview_to=out_dir if SAVE_PREVIEWS else None,
                    base_name=f"{img_name}_{proj_label}",
                    preview_mode=PROJECTION_MODE,
                )
                df_foxa2_3d["lif_file"] = nd2_file.name
                df_foxa2_3d["image_name"] = img_name
                df_foxa2_3d["projection"] = proj_label
                df_foxa2_3d.to_csv(out_dir / f"{img_name}_{proj_label}_FOXA2_3D_metrics.csv", index=False)
                per_marker_dfs.append(df_foxa2_3d)

            # --- LaminB1 ---
            if PROCESS_LAMINB1_3D:
                print("  -> Computing LaminB1 robust loss metrics + overlays...")

                # DAPI MIP for overlay PNGs
                dapi_mip_u8 = (norm_img(dapi_zyx.max(axis=0)) * 255.0 + 0.5).astype(np.uint8)

                lamin_out_dir = out_dir / "LAMINB1"
                img_name_with_proj = f"{img_name}_{proj_label}"

                df_lamin_3d, lamin_summary = run_laminb1_pipeline(
                    marker_zyx=laminb1_zyx,
                    nuc_labels_zyx=nuc_labels_zyx,
                    nuc_labels_2d=nuc_lab_2d,
                    df_nuc3d=df_nuc3d,
                    px_um=PIXEL_SIZE_UM,
                    z_um=Z_SIZE_UM,
                    out_dir=lamin_out_dir,
                    img_name=img_name_with_proj,
                    dapi_mip_u8=dapi_mip_u8,
                    params=LAMINB1_PARAMS,
                )

                df_lamin_3d["lif_file"] = nd2_file.name
                df_lamin_3d["image_name"] = img_name
                df_lamin_3d["projection"] = proj_label

                # Save LaminB1 per-nucleus metrics (includes thickness if run_laminb1_pipeline provides it)
                df_lamin_3d.to_csv(
                    lamin_out_dir / f"{img_name}_{proj_label}_LAMINB1_per_nucleus.csv",
                    index=False
                )

                # Optional sanity check: confirm thickness columns exist
                expected_cols = ["LAMINB1_thick_p50_um", "LAMINB1_thick_p90_um"]
                missing = [c for c in expected_cols if c not in df_lamin_3d.columns]
                if missing:
                    print(f"[WARN] LaminB1 thickness columns missing in df_lamin_3d: {missing}. "
                        f"Add them inside run_laminb1_pipeline().")

                per_marker_dfs.append(df_lamin_3d)
                marker_summaries["LAMINB1"] = lamin_summary

            # --- Merge ---
            df_merged = df_nuc3d.copy()
            for df_m in per_marker_dfs:
                cols_to_drop = ["lif_file", "image_name", "projection", "nucleus_voxels"]
                cols_to_drop = [c for c in cols_to_drop if c in df_m.columns]
                df_merged = df_merged.merge(df_m.drop(columns=cols_to_drop), on="label", how="left")

            df_merged.to_csv(out_dir / f"{img_name}_{proj_label}_per_nucleus_all_markers_3D.csv", index=False)

            # --- Per-image summary row ---
            summary_row = {
                "lif_file": nd2_file.name,
                "image_name": img_name,
                "projection": proj_label,
                "n_nuclei_3D": int(df_nuc3d["label"].nunique()),
                "voxel_volume_um3": voxel_vol,
            }

            # Store LaminB1 summary + extra helpful fields if present
            if "LAMINB1" in marker_summaries:
                s = marker_summaries["LAMINB1"]
                # required keys (expected by your old code path)
                summary_row["LAMINB1_n_positive_cells"] = s.get("n_positive_cells", np.nan)
                summary_row["LAMINB1_fraction_positive_cells"] = s.get("fraction_positive_cells", np.nan)

                # extra debug/QA keys (optional)
                for k in [
                    "n_valid_nuclei", "n_unknown_nuclei",
                    "n_loss_cells", "n_healthy_cells",
                    "fraction_loss_cells_valid", "fraction_healthy_cells_valid",
                    "thr_median_acrossZ", "bg_median_acrossZ", "bg_sigma_acrossZ",
                    "boundary_cov_min", "rim_ratio_min", "rim_zscore_min",
                    "z_active_frac_min",
                ]:
                    if k in s:
                        summary_row[f"LAMINB1_{k}"] = s[k]

            summary_rows.append(summary_row)

    if summary_rows:
        df_summary = pd.DataFrame(summary_rows)
        df_summary.to_csv(out_root / "GLOBAL_summary_per_image_3D.csv", index=False)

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

    print("\nAll ND2 stacks processed (DAPI nuclei + SOX2 / FOXA2 / LaminB1 3D metrics).")


if __name__ == "__main__":
    main()
