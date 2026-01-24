# main_pipeline.py
"""
Unified 2D/3D image analysis pipeline.

Supports multiple input formats (LIF, OME-TIFF) and analyzes:
  - DAPI: 2D + 3D nuclei segmentation
  - SOX2: 2D + 3D intensity metrics
  - TOM20: 2D segmentation + 3D fiber analysis
"""

from __future__ import annotations

from pathlib import Path
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
import imageio.v2 as iio
import torch

from skimage.segmentation import find_boundaries
from skimage.color import label2rgb
from skimage.measure import regionprops_table as rpt

from dapi_analysis import (
    segment_dapi,
    extract_dapi_features,
    nuclei_3d_from_2d_seeds,
)

from sox2_analysis import segment_sox2, sox2_3d_metrics

from tom20_analysis_THE_ONE_modified import analyze_tom20_3d

from cellpose import models

from helper import (
    _init_cellpose_device,
    ensure_dir,
    iter_lif_paths,
    iter_tiff_paths,
    save_raw_channel,
    save_boundaries_overlay,
    save_labels_overlay,
    project_from_czyx,
    load_lif_images_fullstack,
    load_tiff_images_fullstack,
)


# -------------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------------

# Input/Output Settings
INPUT_MODE = "TIFF"  # Choose "LIF" or "TIFF"
LIF_INPUT = "/Volumes/PortableSSD/TOM20_lif"
TIFF_INPUT = "/Volumes/PortableSSD/TOM20_tiff/ALL"
BASE_OUT_DIR = "/Volumes/PortableSSD/TOM20_3d_new_analysis"

# Channel Configuration
DEFAULT_CHANNELS = {"DAPI": 0, "SOX2": 1, "TOM20": 2}

# Physical Parameters (micrometers)
PIXEL_SIZE_UM = 0.2405
Z_SIZE_UM = 0.2999

# Projection Settings for 2D Segmentation
PROJECTIONS = ["median"]
PROJ_LABEL = {"max": "MIP", "mean": "AIP", "median": "MedIP"}

# 3D Analysis Options
PROCESS_TOM20_3D = True
EXPORT_3D_PREVIEWS = True
EXPORT_3D_PREVIEW_MODE = "median"
EXPORT_3D_PREVIEW_2D_GRAPH = True

# DAPI 3D Segmentation Parameters
DAPI_SMOOTH_SIGMA_XYZ = (0.5, 0.8, 0.8)
DAPI_SEED_DILATE_XY = 0

# Device Selection for Cellpose
USE_GPU = False
USE_MPS = True


DEVICE, DEVICE_NAME = _init_cellpose_device()
print(f"[INFO] Using {DEVICE_NAME} for Cellpose.")
CELLPOSE_MODEL = models.CellposeModel(device=DEVICE, model_type="cyto3")


# -------------------------------------------------------------------------
# Helpers (imported from helper.py)
# -------------------------------------------------------------------------

# All helper functions have been moved to helper.py
# See that file for:
# - _init_cellpose_device
# - ensure_dir
# - iter_lif_paths
# - iter_tiff_paths
# - norm_img
# - save_raw_channel
# - save_boundaries_overlay
# - save_labels_overlay
# - _read_plane
# - project_from_czyx
# - load_lif_images_fullstack
# - load_tiff_images_fullstack


# -------------------------------------------------------------------------
# Main Pipeline
# -------------------------------------------------------------------------

def main() -> None:
    run_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = Path(BASE_OUT_DIR) / f"Analysis_TOM20_{run_time}"
    ensure_dir(out_root)

    print(f"\nSelected projections: {PROJECTIONS}")

    mode = INPUT_MODE.upper()
    if mode == "LIF":
        lif_paths = iter_lif_paths(LIF_INPUT)
        if not lif_paths:
            print(f"No .lif files found in {LIF_INPUT}")
            return
        print(f"\nFound {len(lif_paths)} LIF file(s).")
        input_files = lif_paths
    elif mode == "TIFF":
        tiff_paths = iter_tiff_paths(TIFF_INPUT)
        if not tiff_paths:
            print(f"No TIFF files found in {TIFF_INPUT}")
            return
        print(f"\nFound {len(tiff_paths)} TIFF file(s).")
        input_files = tiff_paths
    else:
        raise ValueError("INPUT_MODE must be either 'LIF' or 'TIFF'.")

    all_data_global: list[pd.DataFrame] = []
    all_summaries: list[dict] = []

    for lif_file in input_files:
        print(f"\n===== Processing input file: {lif_file} =====")
        per_file_root = out_root / lif_file.stem
        ensure_dir(per_file_root)

        if mode == "LIF":
            stacks = load_lif_images_fullstack(lif_file)
        else:  # TIFF mode: one stack per TIFF file
            stacks = load_tiff_images_fullstack(lif_file)

        all_data_this_file: list[pd.DataFrame] = []

        for idx, (img_name, arr_czyx) in enumerate(stacks, start=1):
            C, Z, Y, X = arr_czyx.shape
            if C <= max(DEFAULT_CHANNELS.values()):
                print(f"  >> Skipping [{idx}]: {img_name} | CZYX={arr_czyx.shape}")
                continue

            print(f"\n--- Image [{idx}]: {img_name} | CZYX={arr_czyx.shape} ---")
            per_img_root = per_file_root
            ensure_dir(per_img_root)

            for proj in PROJECTIONS:
                arr_cyx = project_from_czyx(arr_czyx, proj)
                label_txt = PROJ_LABEL[proj]
                if any(ch >= arr_cyx.shape[0] for ch in DEFAULT_CHANNELS.values()):
                    print(
                        f"     Skipped {label_txt}: channel indices out of range for shape {arr_cyx.shape}"
                    )
                    continue

                dapi = arr_cyx[DEFAULT_CHANNELS["DAPI"]]
                sox2 = arr_cyx[DEFAULT_CHANNELS["SOX2"]]
                tom20 = arr_cyx[DEFAULT_CHANNELS["TOM20"]]

                out_dir_2d = per_img_root / f"{img_name}_{label_txt}"
                ensure_dir(out_dir_2d)

                # Debug raw channels
                for ci in range(arr_cyx.shape[0]):
                    save_raw_channel(
                        arr_cyx[ci],
                        out_dir_2d / f"DEBUG_channel{ci}_{label_txt}.png",
                    )

                save_raw_channel(dapi, out_dir_2d / f"step1_raw_DAPI_{label_txt}.png")
                save_raw_channel(tom20, out_dir_2d / f"step2_raw_TOM20_{label_txt}.png")
                save_raw_channel(sox2, out_dir_2d / f"step3_raw_SOX2_{label_txt}.png")

                # ---------------- DAPI + SOX2 SEGMENTATION ----------------
                dapi_masks = segment_dapi(
                    img_cyx=arr_cyx,
                    dapi_channel=DEFAULT_CHANNELS["DAPI"],
                    cellpose_model=CELLPOSE_MODEL,
                )
                sox2_masks = segment_sox2(
                    img_cyx=arr_cyx,
                    sox2_channel=DEFAULT_CHANNELS["SOX2"],
                    cellpose_model=CELLPOSE_MODEL,
                )

                unique_dapi = np.unique(dapi_masks)
                print(
                    f"    DAPI segmentation labels (first 10): "
                    f"{unique_dapi[:10]}{'...' if len(unique_dapi) > 10 else ''}"
                )
                print(f"    Number of DAPI nuclei detected: {dapi_masks.max()}")

                if dapi_masks.max() == 0:
                    print(f"    [WARN] No nuclei segmented in {img_name}, skipping.")
                    continue

                save_boundaries_overlay(
                    dapi,
                    dapi_masks,
                    out_dir_2d / f"step4_mask_boundaries_DAPI_{label_txt}.png",
                )
                save_labels_overlay(
                    dapi,
                    dapi_masks,
                    out_dir_2d / f"step5_labels_overlay_DAPI_{label_txt}.png",
                )
                save_boundaries_overlay(
                    sox2,
                    sox2_masks,
                    out_dir_2d / f"step6_mask_boundaries_SOX2_{label_txt}.png",
                )
                save_labels_overlay(
                    sox2,
                    sox2_masks,
                    out_dir_2d / f"step7_labels_overlay_SOX2_{label_txt}.png",
                )

                # 2D per-nucleus geom + DAPI intensity
                marker_channels = {"DAPI": DEFAULT_CHANNELS["DAPI"]}
                df_feats = extract_dapi_features(arr_cyx, dapi_masks, marker_channels)
                if df_feats is None or df_feats.empty:
                    df_feats = pd.DataFrame(
                        columns=[
                            "label",
                            "nucleus_area_px",
                            "nucleus_eccentricity",
                            "nucleus_cy_px",
                            "nucleus_cx_px",
                            "DAPI_mean_intensity",
                            "DAPI_max_intensity",
                        ]
                    )

                # ---------------- 3D DAPI nuclei ----------------
                dapi_zyx = arr_czyx[DEFAULT_CHANNELS["DAPI"]].astype(
                    np.float32, copy=False
                )
                nuc_labels_zyx, df_nuc3d = nuclei_3d_from_2d_seeds(
                    dapi_zyx=dapi_zyx,
                    dapi_labels_2d=dapi_masks,
                    px_um=PIXEL_SIZE_UM,
                    z_um=Z_SIZE_UM,
                    smooth_sigma_xyz=DAPI_SMOOTH_SIGMA_XYZ,
                    seed_dilate_xy=DAPI_SEED_DILATE_XY,
                    save_preview_to=out_dir_2d,
                    preview_name=f"{img_name}_nuclei3D",
                )
                # Boolean nuclei mask for TOM20 distance gating
                nuc_mask_zyx = nuc_labels_zyx > 0

                df_nuc3d["lif_file"] = lif_file.name
                df_nuc3d["image_name"] = img_name
                df_nuc3d["projection"] = label_txt
                df_nuc3d.to_csv(
                    out_dir_2d / f"{img_name}_{label_txt}_nuclei3D_voxels.csv",
                    index=False,
                )

                # ---------------- 3D SOX2 metrics ----------------
                sox2_zyx = arr_czyx[DEFAULT_CHANNELS["SOX2"]].astype(
                    np.float32, copy=False
                )
                df_sox2_3d, sox2_pos_zyx = sox2_3d_metrics(
                    nuc_labels_zyx=nuc_labels_zyx,
                    sox2_zyx=sox2_zyx,
                    px_um=PIXEL_SIZE_UM,
                    z_um=Z_SIZE_UM,
                    save_preview_to=out_dir_2d,
                    base_name=f"{img_name}_{label_txt}",
                    preview_mode=EXPORT_3D_PREVIEW_MODE,
                )
                df_sox2_3d["lif_file"] = lif_file.name
                df_sox2_3d["image_name"] = img_name
                df_sox2_3d["projection"] = label_txt
                df_sox2_3d.to_csv(
                    out_dir_2d / f"{img_name}_{label_txt}_SOX2_3D_metrics.csv",
                    index=False,
                )

                # Merge 3D metrics into per-cell table
                df = df_feats.copy()
                if not df.empty and not df_nuc3d.empty:
                    df = df.merge(
                        df_nuc3d[
                            [
                                "label",
                                "nucleus_voxels",
                                "volume_um3",
                                "height_um",
                                "equiv_radius_um",
                            ]
                        ],
                        on="label",
                        how="left",
                    )
                if not df.empty and not df_sox2_3d.empty:
                    df = df.merge(
                        df_sox2_3d[
                            [
                                "label",
                                "SOX2_mean_intensity_3D",
                                "SOX2_max_intensity_3D",
                                "SOX2_intensity_sum_3D",
                                "SOX2_pos_voxels_3D",
                                "SOX2_pos_volume_um3",
                                "SOX2_pos_fraction_3D",
                            ]
                        ],
                        on="label",
                        how="left",
                    )

                # ---------------- 3D TOM20 analysis ----------------
                if PROCESS_TOM20_3D:
                    tom_zyx = arr_czyx[DEFAULT_CHANNELS["TOM20"]].astype(
                        np.float32, copy=False
                    )
                    projection_label = PROJ_LABEL[EXPORT_3D_PREVIEW_MODE]
                    metrics, bin3d, skel3d, dbg, tom20_mask2d = analyze_tom20_3d(
                        tom20_zyx=tom_zyx,
                        out_dir=out_dir_2d,
                        base_name=img_name,
                        pixel_size_um=PIXEL_SIZE_UM,
                        z_size_um=Z_SIZE_UM,
                        nuclei_mask_zyx=nuc_mask_zyx,          # 3D DAPI mask
                        projection_label=projection_label,
                        projection_mode=EXPORT_3D_PREVIEW_MODE,
                        export_previews=EXPORT_3D_PREVIEWS,
                    )

                    # attach input-file metadata to metrics
                    metrics["lif_file"] = lif_file.name
                    metrics["image_name"] = img_name
                    metrics["projection"] = label_txt
                    all_summaries.append(metrics)

                    # SOX2 inside SOX2 mask (per nucleus)
                    sox2_only = np.where(sox2_masks > 0, sox2.astype(np.float32), 0)
                    sox2_in_SOX2 = rpt(
                        dapi_masks,
                        intensity_image=sox2_only,
                        properties=["label", "mean_intensity", "max_intensity"],
                    )

                    # TOM20 inside TOM20 mask (per nucleus)
                    tom20_only = np.where(tom20_mask2d > 0, tom20.astype(np.float32), 0)
                    tom20_in_TOM20 = rpt(
                        dapi_masks,
                        intensity_image=tom20_only,
                        properties=["label", "mean_intensity", "max_intensity"],
                    )

                    # Overlap fractions
                    overlap_sox2 = rpt(
                        dapi_masks,
                        intensity_image=(sox2_masks > 0).astype(np.uint8),
                        properties=["label", "mean_intensity"],
                    )
                    overlap_tom20 = rpt(
                        dapi_masks,
                        intensity_image=(tom20_mask2d > 0).astype(np.uint8),
                        properties=["label", "mean_intensity"],
                    )

                    # SOX2 area inside each DAPI nucleus
                    sox2_area = rpt(
                        dapi_masks,
                        intensity_image=(sox2_masks > 0).astype(np.uint8),
                        properties=["label", "mean_intensity", "area"],
                    )
                    sox2_area_df = pd.DataFrame(sox2_area)
                    sox2_area_df["SOX2_area_px"] = (
                        sox2_area_df["mean_intensity"] * sox2_area_df["area"]
                    )
                    sox2_area_df = sox2_area_df[["label", "SOX2_area_px"]]

                    # TOM20 area inside each DAPI nucleus
                    tom20_area = rpt(
                        dapi_masks,
                        intensity_image=(tom20_mask2d > 0).astype(np.uint8),
                        properties=["label", "mean_intensity", "area"],
                    )
                    tom20_area_df = pd.DataFrame(tom20_area)
                    tom20_area_df["TOM20_area_px"] = (
                        tom20_area_df["mean_intensity"] * tom20_area_df["area"]
                    )
                    tom20_area_df = tom20_area_df[["label", "TOM20_area_px"]]

                    # Assemble final per-cell dataframe with all per-nucleus metrics
                    df = (
                        df
                        .merge(
                            pd.DataFrame(sox2_in_SOX2).rename(
                                columns={
                                    "mean_intensity": "SOX2_mean_intensity_in_SOX2",
                                    "max_intensity": "SOX2_max_intensity_in_SOX2",
                                }
                            ),
                            on="label",
                            how="left",
                        )
                        .merge(
                            pd.DataFrame(tom20_in_TOM20).rename(
                                columns={
                                    "mean_intensity": "TOM20_mean_intensity_in_TOM20",
                                    "max_intensity": "TOM20_max_intensity_in_TOM20",
                                }
                            ),
                            on="label",
                            how="left",
                        )
                        .merge(
                            pd.DataFrame(overlap_sox2)[["label", "mean_intensity"]]
                            .rename(
                                columns={"mean_intensity": "frac_nucleus_in_SOX2mask"}
                            ),
                            on="label",
                            how="left",
                        )
                        .merge(
                            pd.DataFrame(overlap_tom20)[["label", "mean_intensity"]]
                            .rename(
                                columns={
                                    "mean_intensity": "frac_nucleus_in_TOM20mask"
                                }
                            ),
                            on="label",
                            how="left",
                        )
                        .merge(sox2_area_df, on="label", how="left")
                        .merge(tom20_area_df, on="label", how="left")
                    )

                    df["DAPI_minus_SOX2_px"] = (
                        df["nucleus_area_px"] - df["SOX2_area_px"]
                    )
                    df["DAPI_minus_TOM20_px"] = (
                        df["nucleus_area_px"] - df["TOM20_area_px"]
                    )

                # ---------------- Add metadata + save per-image table ----------------
                df["lif_file"] = lif_file.name  # will be .lif or .tif
                df["image_name"] = img_name
                df["projection"] = label_txt
                df["mask_type"] = "nuclei_dapi"

                out_csv = out_dir_2d / f"{img_name}_{label_txt}_cells_nuclei_ALL.csv"
                df.to_csv(out_csv, index=False)
                all_data_this_file.append(df)

        # Per-file aggregate
        if all_data_this_file:
            df_file = pd.concat(all_data_this_file, ignore_index=True)
            df_file.to_csv(
                per_file_root / f"{lif_file.stem}_ALL_cells_nuclei_all_projections.csv",
                index=False,
            )
            all_data_global.append(df_file)

    # Global aggregates
    if all_data_global:
        df_all = pd.concat(all_data_global, ignore_index=True)
        df_all.to_csv(
            out_root / "GLOBAL_ALL_cells_nuclei_all_projections.csv",
            index=False,
        )

    if all_summaries:
        df_summary = pd.DataFrame(all_summaries)
        df_summary.to_csv(out_root / "GLOBAL_summary.csv", index=False)

    print("\nAll selected projections + per-image 3D processed for all input files.")


if __name__ == "__main__":
    main()
