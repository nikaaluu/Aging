# DAPI + LaminB1 + FOXA2 + SOX2 Analysis Pipeline

This workflow implements a combined image-analysis pipeline for microscopy stacks that contain these **four channels**:
- **DAPI** (nuclei segmentation + nucleus metrics + label map)
- **LaminB1** (nuclear rim/annulus signal metrics + classification)
- **FOXA2** (per-nucleus intensity + bright-voxel metrics)
- **SOX2** (per-nucleus intensity + bright-voxel metrics)

## What this pipeline does

### High-level logic
The pipeline iterates over microscopy **stacks** and then over **images within each stack**, extracts the channels, creates a projection, and then runs four channel-specific workflows: **DAPI**, **LaminB1**, **FOXA2**, **SOX2**.

### Outputs
At the end, the outputs produced are typically:
- **Per-nucleus table (DAPI)**  
  Nucleus ID, 2D morphology, (optional) 2.5D/volume proxy, DAPI intensity metrics, QC flags.
- **LaminB1 per-nucleus metrics**  
  Annulus/rim features, rim/core ratios, thickness proxies, classification (e.g., “healthy vs loss”), QC flags.
- **FOXA2 per-nucleus metrics**  
  Mean/Max/Sum intensity, bright voxel count, bright fraction, QC flags.
- **SOX2 per-nucleus metrics**  
  Mean/Max/Sum intensity, bright voxel count, bright fraction, QC flags.
- **Preview images / QC overlays** per module  
  Nuclei overlays, masked intensity previews, annulus overlays, classification previews, etc.

> **Important dependency:** DAPI runs first and produces the **nucleus label map / mask** used by LaminB1/FOXA2/SOX2 for “per-nucleus” aggregation.

## Input data assumptions

### Required
1. A multichannel microscopy stack that contains at least:
   - DAPI channel
   - LaminB1 channel
   - FOXA2 channel
   - SOX2 channel
2. Z-stacks are expected for steps that operate on full volumes (or 2.5D proxies).

### Expected format
- The overview diagram assumes stack handling in **CZYX** ordering.
- Each “image in stack” is processed independently (with shared configuration).

---

## Pipeline steps in detail

## 1) Stack loop and image loop (orchestration layer)
1. Check whether any stacks are available.
2. Load the next stack (**CZYX**).
3. Check whether the stack contains images to process.
4. Extract the **4 channels** (DAPI, LaminB1, FOXA2, SOX2).
5. Create a projection (Max/Mean/Median) for 2D-based segmentation/metrics steps and previews/QC overlays.
6. Run per-channel workflows.
7. Repeat for the next image in the stack.
8. Repeat for the next stack until none remain.

![Pipeline overview](/Flowcharts/FOXA2_LaminB1_Analysis.jpg)

## 2) DAPI workflow (nuclei segmentation + 2D/2.5D metrics)
The DAPI branch is responsible for **nucleus detection/segmentation** and generating a **label image** that can be used to assign foci to nuclei.

It is noteworthy that this pipeline processes DAPI image stacks (Z, Y, X) but not in a true 3D segmentation. Instead, we generated a pseudo-3D (2.5D) DAPI mask by thresholding and cleaning each Z-slice independently and stacking the results into a 3D boolean volume. This produces a volume-shaped mask that is useful for restricting downstream analysis in 3D stacks, but it should be interpreted as slice-wise thresholding since it's not a true 3D instance segmentation (no cross-slice linking/3D object modeling).

Steps: 
1. Extract DAPI in ZYX order.
2. Normalize to uint8.
3. Max intensity projection.
4. Segment nuclei with **Cellpose** (model: `cyto3`).
5. Obtain nucleus label image.
6. If no nuclei found → stop DAPI branch for that image.
7. If nuclei found:
   - Count nuclei
   - Expand to 2.5D and repeat over Z-stack (construct a 3D DAPI mask)
   - Compute 2D metrics and 2.5D volume
8. Save previews:
   - DAPI overlay
   - Raw channel preview

**Key artifact produced by this module**
- A nucleus label map / mask used downstream for:
  - Assigning 53BP1 foci to nuclei
  - Normalizing foci counts per nucleus

![Pipeline overview](/Flowcharts/1_DAPI.jpg)

## 3) LaminB1 Workflow (Rim/Annulus Signal + Classification)
This module analyzes **LaminB1** signal at the **nuclear boundary** using a DAPI-derived nucleus mask/label image. It focuses on rim/annulus features to support classification such as **Healthy vs Loss**, and produces per-nucleus metrics.

### Steps 
1. Extract LaminB1 **3D stack**
2. Normalize intensity
3. Apply nuclei mask (restrict analysis to nuclear regions)
4. Define **annulus** at the nuclear boundary
5. Detect LaminB1 signal in the annulus
6. Classify nuclei (e.g., **Healthy vs Loss**)
7. Calculate additional features:
   - Rim/Core ratio
   - Thickness proxy
8. Save classification + metrics

![Pipeline overview](/Flowcharts/3_LAMINB1.jpg)

#### The Outputs Produced for this specific module:
- **Per-nucleus LaminB1 metrics**
  - Rim/core ratio
  - Rim thickness proxy
  - Annulus intensity stats (as implemented)
  - QC flags
- **Per-nucleus classification**
  - Example: *Healthy vs Loss*
- **Preview/QC images**
  - Annulus overlay
  - Classification overlay
  - Masked LaminB1 previews

## 4) FOXA2 Workflow (Per-nucleus Intensity + Bright-Voxel Metrics)

This module computes **per-nucleus FOXA2 intensity** features by masking the FOXA2 channel with the DAPI-derived nuclei mask/labels.

## Pipeline steps (as implemented)
1. Extract FOXA2 **3D stack**
2. Normalize intensity
3. Apply nuclei mask
4. Compute per-nucleus metrics:
   - Mean, Max, Sum intensity
5. Count bright voxels (threshold-based)
6. Calculate bright fraction
7. Save per-nucleus FOXA2 metrics

![Pipeline overview](/Flowcharts/3_FOXA2.jpg)

#### The Outputs Produced for this specific module:
- **Per-nucleus FOXA2 metrics**
  - Mean / Max / Sum intensity
  - Bright voxel count
  - Bright fraction (bright voxels / total voxels in nucleus)
  - QC flags
- **Preview/QC images** (optional but recommended)
  - Masked FOXA2 preview
  - Per-nucleus overlays (if implemented)

## 5) SOX2 Workflow (Per-nucleus Intensity + Bright-Voxel Metrics)
This module computes **per-nucleus SOX2 intensity** features by masking the SOX2 channel with the DAPI-derived nuclei mask/labels.
It follows the same logic pattern as FOXA2, with an additional **aggregate statistics** step.

## Pipeline steps (as in the workflow diagram)
1. Extract SOX2 **3D stack**
2. Normalize intensity
3. Apply nuclei mask
4. Get per-nucleus metrics:
   - Mean, Max, Sum intensity
5. Count bright voxels
6. Calculate bright fraction
7. Aggregate statistics
8. Save SOX2 3D metrics

![Pipeline overview](/Flowcharts/2_SOX2.jpg)

#### The Outputs Produced for this specific module:
- **Per-nucleus SOX2 metrics**
  - Mean / Max / Sum intensity (within each nucleus)
  - Bright voxel count (per nucleus)
  - Bright fraction (bright voxels / total voxels in nucleus)
  - QC flags (if used)
- **Aggregate statistics** (image-level summary derived from per-nucleus data)
  - e.g., mean/median across nuclei, distributions, counts, etc. (as implemented)

---

## Module overview 

### DAPI module (nuclei segmentation)
- Input: DAPI (3D stack)
- Output: nucleus label image + per-nucleus morphology/intensity metrics
- Role: provides nucleus IDs / masks for downstream modules

### LaminB1 module (nuclear rim signal)
- Input: LaminB1 (3D stack) + nucleus mask/labels from DAPI
- Output: rim/annulus metrics + classification + QC previews

### FOXA2 module (per-nucleus intensity)
- Input: FOXA2 (3D stack) + nucleus mask/labels from DAPI
- Output: per-nucleus intensity stats + bright voxel metrics + QC previews

### SOX2 module (per-nucleus intensity)
- Input: SOX2 (3D stack) + nucleus mask/labels from DAPI
- Output: per-nucleus intensity stats + bright voxel metrics + QC previews

---

## Notes / best-practice assumptions
- If **no nuclei are detected**, all “per-nucleus” marker modules (LaminB1/FOXA2/SOX2) should be skipped for that image.
- Keep channel mapping configurable (channel indices differ across microscopes/exporters).
- Save intermediate masks/overlays for QC (helps debug segmentation + classification).
