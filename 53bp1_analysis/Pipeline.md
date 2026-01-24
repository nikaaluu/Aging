# DAPI + γH2AX (53BP1) + p21 + SOX2 Analysis Pipeline

This workflow implements a combined image-analysis pipeline for microscopy stacks that contain **four channels**:
- **DAPI** (nuclei segmentation + 2D/3D nucleus metrics)
- **γH2AX / 53BP1** (DNA damage foci detection + foci-per-nucleus metrics)
- **p21** (per-nucleus 3D intensity and bright-fraction metrics)
- **SOX2** (per-nucleus 3D intensity and bright-fraction metrics)

The pipeline is designed for **robust, automated batch processing** of multichannel Z-stacks.

## What this pipeline does

### High-level logic
The pipeline iterates over microscopy **stacks**, then over **images within each stack**, extracts the four channels, creates a projection (max/mean/median depending on configuration), and executes four channel-specific workflows: **DAPI**, **γH2AX**, **p21**, and **SOX2**.

### Outputs (typical)
At the end of the pipeline, you obtain:
- **Per-nucleus table** (nucleus ID, 2D morphology, 3D volume)
- **Per-nucleus foci table** (γH2AX / 53BP1 foci counts, intensities, QC flags)
- **p21 per-nucleus metrics** (mean / max / sum intensity, bright fraction)
- **SOX2 per-nucleus metrics** (mean / max / sum intensity, bright fraction)
- **Per-image and per-stack summary statistics**
- **Preview images / QC overlays** (segmentation overlays, foci detection overlays, raw-channel previews)

## Input data assumptions

### Required
- A multichannel microscopy stack containing at least:
  - DAPI channel
  - γH2AX / 53BP1 channel
  - p21 channel
  - SOX2 channel
- Z-stacks are required for all 3D measurements.

### Expected format
- Stack handling assumes **CZYX ordering** (or conversion to it).
- The DAPI workflow explicitly starts from **Extract DAPI_ZYX**.
- The pipeline extracts **4 channels: DAPI, p21, γH2AX, SOX2**.

## Pipeline steps in detail

## 1) Stack loop and image loop (or field loop)

1. Load a stack.
2. Check whether the stack contains images.
3. Extract four channels (DAPI, p21, γH2AX, SOX2).
4. Create a projection (Max / Mean / Median) for 2D-based steps and previews.
5. Run the per-channel workflows.
6. Continue until no stacks remain.

This is the **orchestration layer** that controls execution order and data flow.

![Pipeline overview](/Flowcharts/2_H2AX_analysis.jpg)

## 2) DAPI workflow (nuclei segmentation + 2D/3D metrics)

The DAPI branch is responsible for **nucleus detection and segmentation** and generates the **label image** used by all downstream workflows.

Steps (as in the DAPI diagram):

1. Extract DAPI in ZYX order.
2. Normalize to uint8.
3. Maximum intensity projection.
4. Segment nuclei using **Cellpose** (model: `cyto3`).
5. Generate nucleus label image.
6. If no nuclei are found → stop DAPI branch for that image.
7. If nuclei are found:
   - Count nuclei
   - Expand segmentation to 3D across the Z-stack
   - Compute 2D nucleus metrics
   - Compute 3D nuclear volumes
8. Save previews:
   - DAPI segmentation overlay
   - Raw DAPI channel preview

**Key artifact produced by this module**
- A nucleus label mask used downstream for:
  - Assigning γH2AX foci to nuclei
  - Computing per-nucleus p21 and SOX2 metrics

![DAPI workflow](/Flowcharts/2_DAPI.jpg)

## 3) γH2AX / 53BP1 workflow (foci detection + per-nucleus metrics)

This branch detects **DNA damage foci** using filtering and peak detection, then assigns foci to nuclei.

Steps:

1. Extract γH2AX 3D stack.
2. Background subtraction.
3. Difference-of-Gaussians (DoG) enhancement.
4. Maximum intensity projection.
5. Peak detection and centroid extraction.
6. Robust thresholding.
7. Filter and validate detected peaks (QC stage).
8. Assign peaks to nuclei using the DAPI label image.
9. Count foci per nucleus.
10. Save:
    - Per-nucleus foci metrics
    - Foci detection preview images

**Dependency on DAPI**
- Per-nucleus counting requires the DAPI nucleus mask to:
  - Assign each detected focus to a nucleus
  - Exclude foci outside nuclear regions

![γH2AX workflow](/Flowcharts/2_H2AX.jpg)

---

## 4) p21 workflow (per-nucleus 3D intensity metrics)

The p21 branch quantifies **p21 expression levels** per nucleus in 3D.

Steps:

1. Extract p21 3D stack.
2. Normalize intensity.
3. Apply DAPI nucleus mask.
4. Compute per-nucleus metrics:
   - Mean intensity
   - Maximum intensity
   - Sum intensity
5. Count bright voxels.
6. Calculate bright fraction.
7. Aggregate per-image statistics.
8. Save p21 metrics.

![p21 workflow](/Flowcharts/2_P21.jpg)

---

## 5) SOX2 workflow (per-nucleus 3D intensity metrics)

The SOX2 branch mirrors the p21 workflow and quantifies **SOX2 expression** per nucleus.

Steps:

1. Extract SOX2 3D stack.
2. Normalize intensity.
3. Apply DAPI nucleus mask.
4. Compute per-nucleus metrics:
   - Mean intensity
   - Maximum intensity
   - Sum intensity
5. Count bright voxels.
6. Calculate bright fraction.
7. Aggregate per-image statistics.
8. Save SOX2 metrics.

![SOX2 workflow](/Flowcharts/2_SOX2.jpg)

---

## Design notes

- DAPI segmentation is performed **once per image** and reused across all marker workflows.
- Projection-based and full-3D measurements are combined for robustness.
- The pipeline is tolerant to partial signal, uneven illumination, and variable staining quality.
- All metrics are stored in **tabular, analysis-ready formats (CSV)**.

---

## Summary

This pipeline provides a **fully automated, modular framework** for quantitative analysis of:
- Nuclear morphology
- DNA damage foci
- Cell-cycle and stemness marker expression

It is suitable for **high-throughput, reproducible microscopy analysis** across large datasets.

