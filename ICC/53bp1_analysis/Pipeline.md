# DAPI + 53BP1 + Nestin Analysis Pipeline 

This workflow implements a combined image-analysis pipeline for microscopy stacks that contain these **three channels**:
- **DAPI** (nuclei segmentation + nucleus metrics)
- **53BP1** (foci detection + foci-per-nucleus metrics)
- **Nestin** (2D + 3D filament/region metrics + skeleton graph metrics)

## What this pipeline does

### High-level logic 
The pipeline iterates over microscopy **stacks** and then over **images within each stack**, extracts the channels, creates a projection, and then runs three channel-specific workflows: **DAPI**, **53BP1**, **Nestin**. 

### Outputs 
At the end, the outputs produced are:
- **Per-nucleus table** 
  Nucleus ID, 2D morphology, (optional) 2.5D/volume proxy, DAPI intensity metrics, QC flags.
- **Per-nucleus foci table** 
  53BP1 peaks/foci counts per nucleus, foci intensities, QC flags.
- **Nestin 2D metrics** 
  Area/coverage, region stats, intensity/texture metrics if used.
- **Nestin 3D metrics** 
  Volumes, region separation stats.
- **Nestin skeleton/graph metrics** 
  Branch counts, lengths, connectivity stats.
- **Preview images / QC overlays** per module 
  Segmentation overlays, foci overlays, masks/skeletons

> **Important dependency:** DAPI runs first and produces the **nucleus label map / mask** used by LaminB1/FOXA2/SOX2 for “per-nucleus” aggregation.

## Input data assumptions

### Required
1. A multichannel microscopy stack that contains at least:
   - DAPI channel
   - 53BP1 channel
   - Nestin channel
2. Z-stacks are expected for steps that operate on full volumes.

### Expected format
- The overview diagram assumes stack handling in **CZYX** ordering.
- The folder arrangement needed for the analysis can be as since in the figure below. 

```mermaid
flowchart TB
  A[Analysis_53BP1_YYYYMMDD_HHMMSS/] --> R[Results.csv]
  A --> C[CORRUPTED_nd2_files.csv]

  A --> D[DAPI/]
  A --> F[53BP1/]
  A --> N[Nestin/]

  subgraph DAPI_pipeline["DAPI pipeline folders"]
    direction TB
    D --> D1[Raw/]
    D1 --> D2[Tophat/]
    D2 --> D3[Threshold/]
    D3 --> D4[Mask/]
    D4 --> D5[Rp/]
    D5 --> D6[Merged/]
    D6 --> D7[Deconv/]
  end

  subgraph BP1_pipeline["53BP1 pipeline folders"]
    direction TB
    F --> F1[Raw/]
    F1 --> F2[Tophat/]
    F2 --> F3[Threshold/]
    F3 --> F4[Mask/]
    F4 --> F5[Rp/]
    F5 --> F6[Merged/]
    F6 --> F7[Deconv/]
  end

  subgraph Nestin_pipeline["Nestin pipeline folders"]
    direction TB
    N --> N1[Raw/]
    N1 --> N2[Tophat/]
    N2 --> N3[Threshold/]
    N3 --> N4[Mask/]
    N4 --> N5[Rp/]
    N5 --> N6[Merged/]
    N6 --> N7[Deconv/]
  end
---

## Pipeline steps in detail

## 1) Stack loop and image loop (orchestration layer)
1. Check whether any stacks are available.
2. Load a stack.
3. Check whether the stack contains images.
4. Extract **three channels** (DAPI, 53BP1, Nestin).
5. Create a projection (Max/Mean/Median) for 2D-based steps and previews/QC overlays.
6. Run the per-channel workflows.
7. Repeat for the next image in the stack.
8. Repeat for the next stack until none remain

![Pipeline overview](/Flowcharts/1_53BP1_analysis.jpg)

## 2) DAPI workflow (nuclei segmentation + 2D/2.5D metrics)
The DAPI module is responsible for **nucleus detection/segmentation** and generating a **label image** that can be used to assign foci to nuclei.

It is noteworthy that this pipeline processes DAPI image stacks (Z, Y, X) but not in a true 3D segmentation. Instead, we generated a pseudo-3D (2.5D) DAPI mask by thresholding and cleaning each Z-slice independently and stacking the results into a 3D boolean volume. This produces a volume-shaped mask that is useful for restricting downstream analysis in 3D stacks, but it should be interpreted as slice-wise thresholding since it's not a true 3D instance segmentation (no cross-slice linking/3D object modeling).

### Steps: 
1. Extract DAPI in ZYX order.
2. Normalize to uint8.
3. Max intensity projection.
4. Segment nuclei with **Cellpose** (model: `cyto3`).
5. Obtain nucleus label image.
6. If no nuclei found → stop DAPI module for that image.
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

## 3) 53BP1 workflow (foci detection + filtering + per-nucleus metrics)
The 53BP1 module detects foci using filtering + peak detection, then counts foci and stores per-nucleus foci metrics. 

Steps:
1. Extract 53BP1 3D stack
2. Background subtraction
3. DoG (Difference-of-Gaussians) enhancement
4. Max-intensity projection
5. Peak detection → centroid finding
6. Robust thresholding
7. Filter & validate peaks (quality control stage)
8. Count foci per nucleus
9. Save:
   - Foci metrics
   - Preview images (QC overlays)

**Dependency on DAPI**
- “Per nucleus” counting implies you use the DAPI label image/mask to:
  - Assign each detected peak to a nucleus (or exclude if outside)
  - Aggregate counts/metrics per nucleus

![Pipeline overview](/Flowcharts/1_53BP1.jpg)

## 4) Nestin workflow (2D + 3D + skeleton graph metrics)
Nestin is analyzed in **two modules**: a 2D projection workflow and a 3D full-stack workflow, then combined into a single Nestin metrics output. 

### 4A) 2D pipeline (projection-based)
1. Extract Nestin 3D stack
2. Create projection
3. Contrast enhancement
4. Background removal
5. Detect filaments
6. Threshold mask
7. Separate regions
8. Compute 2D metrics
9. Save 2D previews

### 4B) 3D pipeline (full-stack)
1. Analyze 3D volume (full stack)
2. Create skeleton
3. Compute graph metrics
4. Separate 3D regions
5. Compute 3D volume metrics
6. Save 3D outputs

### 4C) Combined output
- Nestin metrics are combined: **2D + 3D** into a single result table/artifact. 

![Pipeline overview](/Flowcharts/1_NESTIN.jpg)
