# DAPI + γH2AX + p21 + SOX2 Analysis Pipeline

This workflow implements a combined image-analysis pipeline for microscopy stacks that contain **four channels**:
- **DAPI** (nuclei segmentation + 2D/3D nucleus metrics)
- **γH2AX** (DNA damage foci detection + foci-per-nucleus metrics)
- **p21** (per-nucleus 3D intensity and bright-fraction metrics)
- **SOX2** (per-nucleus 3D intensity and bright-fraction metrics)

The pipeline is designed for **robust, automated batch processing** of multichannel Z-stacks.

## What this pipeline does

### High-level logic
The pipeline iterates over microscopy **stacks**, then over **images within each stack**, extracts the four channels, creates a projection (max/mean/median depending on configuration), and executes four channel-specific workflows: **DAPI**, **γH2AX**, **p21**, and **SOX2**.

### Outputs (typical)
At the end of the pipeline, you obtain:
- **Per-nucleus table** (nucleus ID, 2D morphology, 3D volume)
- **Per-nucleus foci table** (γH2AX foci counts, intensities, QC flags)
- **p21 per-nucleus metrics** (mean / max / sum intensity, bright fraction)
- **SOX2 per-nucleus metrics** (mean / max / sum intensity, bright fraction)
- **Per-image and per-stack summary statistics**
- **Preview images / QC overlays** (segmentation overlays, foci detection overlays, raw-channel previews)

> **Important dependency:** DAPI runs first and produces the **nucleus label map / mask** used by SOX2 for “per-nucleus” aggregation.

## Input data assumptions

### Required
1. A multichannel microscopy stack containing at least:
  - DAPI channel
  - γH2AX channel
  - p21 channel
  - SOX2 channel
2. Z-stacks are expected for steps that operate on full volumes.

### Expected format
- Stack handling assumes **CZYX ordering** (or conversion to it).
- The DAPI workflow explicitly starts from **Extract DAPI_ZYX**.
- The pipeline extracts **4 channels: DAPI, p21, γH2AX, SOX2**.

![Pipeline overview](../Flowcharts/2_h2AX_Output_good.png)

---

## Pipeline steps in detail

## 1) Stack loop and image loop (or field loop)

1. Check whether any stacks are available.
2. Load a stack.
3. Check whether the stack contains images.
4. Extract **four channels** (DAPI, p21, γH2AX, SOX2).
5. Create a projection (Max/Mean/Median) for 2D-based steps and previews/QC overlays.
6. Run the per-channel workflows.
7. Repeat for the next image in the stack.
8. Repeat for the next stack until none remain

This is the **orchestration layer** that controls execution order and data flow.

![Pipeline overview](../Flowcharts/2_H2AX_analysis.jpg)

## 2) DAPI workflow (nuclei segmentation + 2D/3D metrics)
The DAPI module is responsible for **nucleus detection/segmentation** and generating a **label image** that can be used to assign foci to nuclei.

It is noteworthy that this pipeline processes DAPI image stacks (Z, Y, X) but not in a true 3D segmentation. Instead, we generated a pseudo-3D (2.5D) DAPI mask by thresholding and cleaning each Z-slice independently and stacking the results into a 3D boolean volume. This produces a volume-shaped mask that is useful for restricting downstream analysis in 3D stacks, but it should be interpreted as slice-wise thresholding since it's not a true 3D instance segmentation (no cross-slice linking/3D object modeling).

### Steps:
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
   - Compute 2.5D nuclear volumes
8. Save previews:
   - DAPI segmentation overlay
   - Raw DAPI channel preview

**Key artifact produced by this module**
- A nucleus label mask used downstream for:
  - Assigning γH2AX foci to nuclei
  - Computing per-nucleus p21 and SOX2 metrics

![DAPI workflow](../Flowcharts/1_DAPI.jpg)

## 3) γH2AX workflow (foci detection + per-nucleus metrics)
This module detects **DNA damage foci** using filtering and peak detection, then assigns foci to nuclei.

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
    - Preview images (QC overlays)

**Dependency on DAPI**
- Per-nucleus counting requires the DAPI nucleus mask to:
  - Assign each detected focus to a nucleus (or exclude if outside)
  - Exclude foci outside nuclear regions

![γH2AX workflow](../Flowcharts/2_H2AX.jpg)

## 4) p21 workflow (per-nucleus 3D intensity metrics)

The p21 branch quantifies **p21 expression levels** per nucleus in 3D.

### Steps:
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

![p21 workflow](../Flowcharts/2_P21.jpg)

## 5) SOX2 workflow (per-nucleus 3D intensity metrics)
This module computes **per-nucleus SOX2 intensity** features by masking the SOX2 channel with the DAPI-derived nuclei mask/labels.
It follows the same logic patther as the p21 workflow and quantifies **SOX2 expression** per nucleus.

### Steps 
1. Extract SOX2 **3D stack**.
2. Normalize intensity.
3. Apply DAPI nucleus mask.
4. Compute per-nucleus metrics:
   - Max, Mean, Sum intensity
5. Count bright voxels.
6. Calculate bright fraction.
7. Aggregate per-image statistics.
8. Save SOX2 metrics.

![SOX2 workflow](../Flowcharts/2_SOX2.jpg)



