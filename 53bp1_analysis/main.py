# main.py
# Python 3.9+
# FAST + accurate (z-aware 2.5D) analysis for:
#   - DAPI nuclei (Cellpose, 2D on projection)
#   - 53BP1 foci (FAST z-aware 2.5D; NO full 3D deconv)
#   - Nestin filament mask (2D + 3D)

from __future__ import annotations

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import imageio.v2 as iio
import nd2
import tifffile as tiff
import torch
import cv2
import traceback
import csv

from skimage.segmentation import find_boundaries
from skimage.io import imsave

from cellpose import models

# --- marker modules ---
from dapi import (
    segment_nuclei_2d,
    mask3d_slicewise,
    dapi_overlay,
)

from foci import (
    detect_53bp1_foci_3d_with_optional_deconv,
)

from nestin import (
    nestin_2d_parts,
    nestin_overlay,
    analyze_nestin_3d,
)

from helper import (
    get_current_time,
    ensure_dir,
    iter_stack_paths,
    make_preview_dirs,
    load_stack_images_fullstack,
    project_from_czyx,
    save_png,
    save_raw_channel,
    norm_img
)
# -------------------------------------------------------------------------
# 1) Settings
# -------------------------------------------------------------------------

# INPUT: folder containing ND2 (and optionally TIFF) stacks
INPUT_FOLDER = "/Volumes/PortableSSD/53bp_images/1"

# Base output directory
BASE_OUT_DIR = "/Volumes/PortableSSD/53bp1_analysis"

# Channel order (C index)
CHANNELS = {"DAPI": 0, "53BP1": 1, "Nestin": 2}

# Physical pixel sizes (µm)
PIXEL_SIZE_UM = 0.3234   # XY
Z_SIZE_UM     = 0.9      # Z

# Projections used for 2D segmentation / visuals
PROJECTIONS = ["max"]
PROJ_LABEL = {"max": "MIP", "mean": "AIP", "median": "MedIP"}

# Preview toggles
SAVE_PREVIEWS = True

# Cellpose settings
MODEL_TYPE   = "cyto3"
FLOW_THR     = -2
CELLPROB_THR = -2

# 53BP1 foci (FAST z-aware 2.5D mode)
FOCI = dict(
    mode="2p5d",              # fast + accurate
    deconv_53bp1=False,       # OFF

    # 2.5D parameters (sensible defaults)
    bg_sigma_xy=8.0,          # background subtraction blur sigma
    dog_sigma1_xy=0.8,        # DoG small
    dog_sigma2_xy=1.6,        # DoG large
    min_distance_px=2,        # peak separation in pixels
    boundary_exclude_px=1,    # erode nuclei by 1 px to avoid border artifacts

    mad_k_dog=6.0,            # robust threshold on DoG-MIP
    mad_k_raw=6.0,            # robust threshold on raw(bg-sub)-MIP
    min_dog_abs=0.0,          # absolute floor on DoG-MIP (raise if noisy)
    min_raw_abs=0.0,          # absolute floor on raw-MIP (raise if noisy)

    max_foci_per_nucleus=20,  # safety cap
    save_debug=False,         # avoid huge disk writes
)

# Nestin (filament) detection params
NESTIN = dict(
    min_size=80,
    clahe=True,
    tophat_r=2,
    tubeness=True,
    sigmas=(1, 2, 3),
    threshold="otsu",
    percentile=80,
    soma_dilate_px=8,
)

# DAPI 3D mask (slicewise, conservative)
DAPI3D = dict(
    min_size=30,
    use_tophat=True,
    tophat_r=1,
    guide_pct=70,
)

# Device selection for Cellpose
USE_GPU = False
USE_MPS = True


def _mps_available():
    try:
        return torch.backends.mps.is_available()
    except Exception:
        return False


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
# 3) Main pipeline
# -------------------------------------------------------------------------

def main():
    run_time = get_current_time()
    out_root = Path(BASE_OUT_DIR) / f"Analysis_53BP1_{run_time}"
    ensure_dir(out_root)

    print(f"\nSelected projections: {PROJECTIONS}")
    print(f"Input folder: {INPUT_FOLDER}")
    print(f"Output root:  {out_root}")

    stack_paths = iter_stack_paths(INPUT_FOLDER)
    if not stack_paths:
        print(f"No ND2/TIFF files found in {INPUT_FOLDER}")
        return

    preview_dirs = make_preview_dirs(out_root) if SAVE_PREVIEWS else None

    corrupted_files: list[dict] = []

    # ---------------------------------------------------------------------
    # Global CSV (FIXED): include nestin_metrics columns with proper headers
    # ---------------------------------------------------------------------
    csv_path = out_root / "Results.csv"
    base_cols = [
        "filename", "cell_count", "foci_count",
        "DAPI_area_px_2D", "DAPI_area_um2",
        "DAPI_volume_vox_3D", "DAPI_volume_um3",
        "Nestin_area_px_2D", "Nestin_area_um2",
        "Nestin_area_px_2D_inSoma", "Nestin_area_um2_inSoma",
        "Nestin_area_px_2D_outsideSoma", "Nestin_area_um2_outsideSoma",
        "Nestin_volume_vox_3D", "Nestin_volume_um3",
        "bad", "reason",
    ]

    all_cols: list[str] | None = None
    pending_rows: list[dict] = []

    def append_row(row: dict, extra_cols: list[str] | None = None):
        """
        Append a row to Results.csv with stable column headers.
        We only know the extra Nestin metric keys after first successful analyze_nestin_3d().
        Until then, we buffer rows in pending_rows.
        """
        nonlocal all_cols, pending_rows

        if all_cols is None:
            if extra_cols is None:
                pending_rows.append(row)
                return

            # keep only truly "new" columns
            extra_cols = [c for c in extra_cols if c not in base_cols]
            all_cols = base_cols + extra_cols

            # write header once
            pd.DataFrame(columns=all_cols).to_csv(csv_path, index=False)

            # flush buffered rows
            if pending_rows:
                pd.DataFrame(pending_rows, columns=all_cols).to_csv(
                    csv_path, mode="a", header=False, index=False
                )
                pending_rows.clear()

        pd.DataFrame([row], columns=all_cols).to_csv(
            csv_path, mode="a", header=False, index=False
        )

    # map channel index -> marker key for preview_dirs
    channel_to_marker = {
        CHANNELS["DAPI"]: "dapi",
        CHANNELS["53BP1"]: "foci",
        CHANNELS["Nestin"]: "nestin",
    }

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

            # Channel sanity check
            if max(CHANNELS.values()) >= C:
                print("  >> Skipping: channel indices out of range.")
                append_row(dict(
                    filename=stack_file.name,
                    cell_count=None, foci_count=None,
                    DAPI_area_px_2D=None, DAPI_area_um2=None,
                    DAPI_volume_vox_3D=None, DAPI_volume_um3=None,
                    Nestin_area_px_2D=None, Nestin_area_um2=None,
                    Nestin_area_px_2D_inSoma=None, Nestin_area_um2_inSoma=None,
                    Nestin_area_px_2D_outsideSoma=None, Nestin_area_um2_outsideSoma=None,
                    Nestin_volume_vox_3D=None, Nestin_volume_um3=None,
                    bad=True, reason="channel_out_of_range",
                ))
                continue

            try:
                # 3D volumes per channel
                dapi_zyx   = arr_czyx[CHANNELS["DAPI"]].astype(np.float32, copy=False)
                nestin_zyx = arr_czyx[CHANNELS["Nestin"]].astype(np.float32, copy=False)
                foci_zyx   = arr_czyx[CHANNELS["53BP1"]].astype(np.float32, copy=False)

                # projection for 2D segmentation / display
                proj_mode = PROJECTIONS[0]
                proj_label = PROJ_LABEL[proj_mode]
                arr_cyx = project_from_czyx(arr_czyx, proj_mode)

                dapi2 = arr_cyx[CHANNELS["DAPI"]]
                nest2 = arr_cyx[CHANNELS["Nestin"]]
                foci2 = arr_cyx[CHANNELS["53BP1"]]

                def to_u8(a: np.ndarray) -> np.uint8:
                    return cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

                u8_dapi = to_u8(dapi2)
                u8_nest = to_u8(nest2)
                u8_foci = to_u8(foci2)

                # --- DEBUG / raw projections into marker folders ---
                if SAVE_PREVIEWS and preview_dirs is not None:
                    for ci in range(arr_cyx.shape[0]):
                        marker = channel_to_marker.get(ci, None)
                        if marker is None:
                            continue
                        save_raw_channel(
                            arr_cyx[ci],
                            preview_dirs[marker]["raw"]
                            / f"{img_name}_{proj_label}_channel{ci}_raw.png",
                        )

                # -------------------------------------------------
                # 1) DAPI nuclei (2D Cellpose) + overlay
                # -------------------------------------------------
                nuc_lab = segment_nuclei_2d(
                    u8_dapi,
                    cp_model=CELLPPOSE_MODEL,
                    flow_thr=FLOW_THR,
                    cellprob_thr=CELLPROB_THR,
                ).astype(np.int32, copy=False)

                n_cells = int(nuc_lab.max())

                if n_cells == 0:
                    print(f"    [WARN] No nuclei segmented in {img_name}, skipping metrics.")
                    append_row(dict(
                        filename=stack_file.name, cell_count=0, foci_count=0,
                        DAPI_area_px_2D=0, DAPI_area_um2=0.0,
                        DAPI_volume_vox_3D=0, DAPI_volume_um3=0.0,
                        Nestin_area_px_2D=0, Nestin_area_um2=0.0,
                        Nestin_area_px_2D_inSoma=0, Nestin_area_um2_inSoma=0.0,
                        Nestin_area_px_2D_outsideSoma=0, Nestin_area_um2_outsideSoma=0.0,
                        Nestin_volume_vox_3D=0, Nestin_volume_um3=0.0,
                        bad=True, reason="no_nuclei",
                    ))
                    continue

                print(f"    DAPI nuclei: {n_cells}")

                if SAVE_PREVIEWS and preview_dirs is not None:
                    dapi_ov = dapi_overlay(u8_dapi, nuc_lab, color=(255, 255, 0), thick=2)
                    save_png(
                        preview_dirs["dapi"]["rp"]
                        / f"{img_name}_{proj_label}_DAPI_nuclei_overlay.png",
                        dapi_ov,
                    )

                # -------------------------------------------------
                # 2) 53BP1 foci (FAST z-aware 2.5D)
                # -------------------------------------------------
                (
                    foci_centers,      # list of (z,y,x)
                    foci_mask_mip,     # (Y,X) bool   <-- 2D mask now
                    per_nuc_counts,    # {nuc_label -> count}
                    f_enh_mip,         # (Y,X) float  <-- 2D enhancement map
                ) = detect_53bp1_foci_3d_with_optional_deconv(
                    foci_raw_zyx=foci_zyx,
                    nuc_lab_zyx=nuc_lab,     # pass 2D nuclei labels (do NOT expand to 3D here)
                    params=FOCI,
                    deconv_debug_dir=None,
                    img_name=img_name,
                    proj_label=proj_label,
                )

                foci_count = len(foci_centers)

                if SAVE_PREVIEWS and preview_dirs is not None:
                    rp = np.dstack([u8_foci] * 3)

                    # draw centroids (y,x) for preview
                    for (zc, yc, xc) in foci_centers:
                        yy, xx = int(round(yc)), int(round(xc))
                        if 0 <= yy < rp.shape[0] and 0 <= xx < rp.shape[1]:
                            cv2.circle(rp, (xx, yy), 3, (0, 255, 0), 1, cv2.LINE_AA)

                    save_png(
                        preview_dirs["foci"]["rp"]
                        / f"{img_name}_{proj_label}_foci_rp.png",
                        rp,
                    )

                    merged = np.dstack([u8_foci] * 3)
                    merged[foci_mask_mip] = (0, 255, 0)
                    bnd = find_boundaries(foci_mask_mip, mode="outer")
                    merged[bnd] = (255, 255, 0)
                    save_png(
                        preview_dirs["foci"]["merged"]
                        / f"{img_name}_{proj_label}_foci_merged.png",
                        merged,
                    )

                    # enhancement preview (robust scale)
                    enh = f_enh_mip.astype(np.float32, copy=False)
                    p_hi = float(np.percentile(enh, 99.5)) if np.any(enh > 0) else 1.0
                    enh_u8 = (np.clip(enh / (p_hi + 1e-8), 0, 1) * 255).astype(np.uint8)
                    save_png(
                        preview_dirs["foci"]["tophat"]
                        / f"{img_name}_{proj_label}_foci_enhanced.png",
                        enh_u8,
                    )

                    save_png(
                        preview_dirs["foci"]["mask"]
                        / f"{img_name}_{proj_label}_foci_mask.png",
                        (foci_mask_mip.astype(np.uint8) * 255),
                    )

                # -------------------------------------------------
                # 3) Nestin 2D mask + soma/extras + overlays
                # -------------------------------------------------
                nest2d_mask, nest2d_in_soma, nest2d_out_soma, nest_gate_u8, nest_tube_u8 = nestin_2d_parts(
                    u8_nest,
                    nuc_lab=nuc_lab,
                    params=NESTIN,
                )

                if SAVE_PREVIEWS and preview_dirs is not None:
                    nest_ov = nestin_overlay(u8_nest, nest2d_mask, nuc_lab)
                    save_png(
                        preview_dirs["nestin"]["rp"]
                        / f"{img_name}_{proj_label}_nestin_overlay.png",
                        nest_ov,
                    )
                    base = np.dstack([u8_nest] * 3)
                    bnd = find_boundaries(nest2d_mask, mode="outer")
                    base[bnd] = (0, 255, 255)  # cyan
                    save_png(
                        preview_dirs["nestin"]["rp"] / f"{img_name}_{proj_label}_nestin_overlay_NO_NUCLEI.png",
                        base,
                    )

                    save_png(
                        preview_dirs["nestin"]["tophat"]
                        / f"{img_name}_{proj_label}_nestin_gate.png",
                        nest_gate_u8,
                    )
                    if nest_tube_u8 is not None:
                        save_png(
                            preview_dirs["nestin"]["threshold"]
                            / f"{img_name}_{proj_label}_nestin_tubeness.png",
                            nest_tube_u8,
                        )
                    save_png(
                        preview_dirs["nestin"]["mask"]
                        / f"{img_name}_{proj_label}_nestin_mask.png",
                        (nest2d_mask.astype(np.uint8) * 255),
                    )

                # -------------------------------------------------
                # 4) Build 3D nuclei labels only now (needed for 3D Nestin + DAPI volume)
                #    Use uint16 to reduce memory pressure.
                # -------------------------------------------------
                nuc_lab_zyx = np.repeat(nuc_lab.astype(np.uint16)[None, ...], Z, axis=0)  # (Z,Y,X)

                # -------------------------------------------------
                # 5) Nestin 3D mask + graph metrics (true 3D)
                # -------------------------------------------------
                if SAVE_PREVIEWS and preview_dirs is not None:
                    nestin_out_dir = preview_dirs["nestin"]["merged"].parent
                else:
                    nestin_out_dir = out_root

                nestin_metrics, nestin_mask3d, nestin_skel3d, nestin_soma3d = analyze_nestin_3d(
                    nestin_zyx=nestin_zyx,
                    nuc_lab_zyx=nuc_lab_zyx,
                    out_dir=nestin_out_dir,
                    base_name=img_name,
                    pixel_size_um=PIXEL_SIZE_UM,
                    z_size_um=Z_SIZE_UM,
                    projection_mode=proj_mode,
                    params_2d=NESTIN,
                    soma_dilate_px=NESTIN["soma_dilate_px"],
                    export_previews=SAVE_PREVIEWS,
                )

                # -------------------------------------------------
                # 6) 3D DAPI mask (slicewise 3D, used only for volume)
                #    (FIX: compute ONCE, not twice)
                # -------------------------------------------------
                nuc_union_2d = (nuc_lab > 0)

                dapi_debug_dirs = preview_dirs["dapi"] if (SAVE_PREVIEWS and preview_dirs is not None) else None

                dapi3d = mask3d_slicewise(
                    dapi_zyx,
                    params=DAPI3D,
                    constrain_2d=nuc_union_2d,
                    debug_dirs=dapi_debug_dirs,
                    img_name=img_name,
                    proj_label=proj_label,
                )

                # -------------------------------------------------
                # 7) Metrics
                # -------------------------------------------------
                nuc_union = (nuc_lab > 0)
                dapi_area_px_2d = int(nuc_union.sum())
                dapi_area_um2   = float(dapi_area_px_2d) * (PIXEL_SIZE_UM ** 2)

                dapi_vox = int(dapi3d.sum())
                dapi_um3 = float(dapi_vox) * (PIXEL_SIZE_UM ** 2) * Z_SIZE_UM

                nest_area_px_2d        = int(nest2d_mask.sum())
                nest_area_px_2d_soma   = int(nest2d_in_soma.sum())
                nest_area_px_2d_extras = int(nest2d_out_soma.sum())

                nest_area_um2        = nest_area_px_2d        * (PIXEL_SIZE_UM ** 2)
                nest_area_um2_soma   = nest_area_px_2d_soma   * (PIXEL_SIZE_UM ** 2)
                nest_area_um2_extras = nest_area_px_2d_extras * (PIXEL_SIZE_UM ** 2)

                nestin_vox = int(nestin_mask3d.sum())
                nestin_um3 = float(nestin_vox) * (PIXEL_SIZE_UM ** 2) * Z_SIZE_UM

                row = dict(
                    filename=stack_file.name,
                    cell_count=n_cells,
                    foci_count=foci_count,
                    DAPI_area_px_2D=dapi_area_px_2d,
                    DAPI_area_um2=dapi_area_um2,
                    DAPI_volume_vox_3D=dapi_vox,
                    DAPI_volume_um3=dapi_um3,
                    Nestin_area_px_2D=nest_area_px_2d,
                    Nestin_area_um2=nest_area_um2,
                    Nestin_area_px_2D_inSoma=nest_area_px_2d_soma,
                    Nestin_area_um2_inSoma=nest_area_um2_soma,
                    Nestin_area_px_2D_outsideSoma=nest_area_px_2d_extras,
                    Nestin_area_um2_outsideSoma=nest_area_um2_extras,
                    Nestin_volume_vox_3D=nestin_vox,
                    Nestin_volume_um3=nestin_um3,
                    bad=False,
                    reason="",
                )
                row.update(nestin_metrics)

                append_row(row, extra_cols=list(nestin_metrics.keys()))

                print(
                    f"✓ {stack_file.name} | nuclei={n_cells} foci={foci_count} "
                    f"| DAPI_um3={dapi_um3:.1f} | Nestin_um3={nestin_um3:.1f}"
                )

            except Exception as e:
                print(f"✗ {stack_file.name}: {e}")
                append_row(dict(
                    filename=stack_file.name,
                    cell_count=None, foci_count=None,
                    DAPI_area_px_2D=None, DAPI_area_um2=None,
                    DAPI_volume_vox_3D=None, DAPI_volume_um3=None,
                    Nestin_area_px_2D=None, Nestin_area_um2=None,
                    Nestin_area_px_2D_inSoma=None, Nestin_area_um2_inSoma=None,
                    Nestin_area_px_2D_outsideSoma=None, Nestin_area_um2_outsideSoma=None,
                    Nestin_volume_vox_3D=None, Nestin_volume_um3=None,
                    bad=True, reason=str(e),
                ))

    # If we never got a successful Nestin run, still write a CSV
    if all_cols is None:
        pd.DataFrame(columns=base_cols).to_csv(csv_path, index=False)
        if pending_rows:
            pd.DataFrame(pending_rows, columns=base_cols).to_csv(
                csv_path, mode="a", header=False, index=False
            )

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

    print(f"\nDone. Global Results -> {csv_path}")


if __name__ == "__main__":
    main()
