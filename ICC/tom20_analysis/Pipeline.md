# DAPI + TOM20 + SOX2 Analysis Pipeline

This workflow implements a combined image-analysis pipeline for microscopy stacks that contain these **three channels**:
- **DAPI** (nuclei segmentation + nucleus metrics + label map)
- **TOM20** (mitochondrial network segmentation + skeletonization + mitochondrial morphology metrics)
- **SOX2** (per-nucleus intensity + bright-voxel metrics)

## What this pipeline does

### High-level logic
The pipeline iterates over microscopy **stacks** and then over **images within each stack**, extracts the channels, creates a projection, and then runs three channel-specific workflows: **DAPI**, **TOM20**, **SOX2**.

### Outputs
At the end, the outputs produced are:
- **Per-nucleus table**  
  Nucleus ID, 2D morphology, (optional) 2.5D/volume proxy, DAPI intensity metrics, QC flags.
- **TOM20 mitochondrial metrics**  
  Mitochondrial body voxels, skeleton voxels, mitochondrial counts, network graph metrics, QC flags.
- **SOX2 per-nucleus metrics**  
  Mean/Max/Sum intensity, bright voxel count, bright fraction, QC flags.
- **Preview images / QC overlays** per module  
  Nuclei overlays, mitochondrial masks, skeleton overlays, graph previews, and QC storyboard panels.

> **Important dependency:** DAPI runs first and produces the **nucleus label map / mask** used by SOX2 for “per-nucleus” aggregation.

## Input data assumptions

### Required
1. A multichannel microscopy stack that contains at least:
   - DAPI channel
   - TOM20 channel
   - SOX2 channel
2. Z-stacks are expected for steps that operate on full volumes.

### Expected format
- The overview diagram assumes stack handling in **CZYX** ordering.
- Each “image in stack” is processed independently (with shared configuration).

---

## Pipeline steps in detail

## 1) Stack loop and image loop (orchestration layer)
1. Check whether any stacks are available.
2. Load the next stack (**CZYX**).
3. Check whether the stack contains images to process.
4. Extract the **3 channels** (DAPI, TOM20, SOX2).
5. Create a projection (Max/Mean/Median) for 2D-based segmentation/metrics steps and previews/QC overlays.
6. Run per-channel workflows.
7. Repeat for the next image in the stack.
8. Repeat for the next stack until none remain.

![Pipeline overview](../Flowcharts/4_TOM20_Flowchart.jpg)

## 2) DAPI workflow (nuclei segmentation + 2D/2.5D metrics)
The DAPI branch is responsible for **nucleus detection/segmentation** and generating a **label image** that can be used to assign per-nucleus measurements for downstream markers.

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
  - Per-nucleus SOX2 intensity measurements
  - Restricting marker analysis to cellular regions if needed

![DAPI](../Flowcharts/1_DAPI.jpg)

## 3) TOM20 Workflow (3D Mitochondrial Network Segmentation + Skeletonization)

This module analyzes **TOM20** signal to characterize **mitochondrial network morphology** using a strict 3D segmentation pipeline followed by **3D skeletonization and graph analysis**.

The workflow enhances mitochondrial tubules, constructs a conservative 3D mask of mitochondrial structures, and then converts this mask into a **mitochondrial skeleton graph** to quantify network structure.

### Steps 
1. Extract TOM20 **3D stack**
2. Preprocess signal:
   - White tophat filtering to remove background
   - Gaussian smoothing
3. Enhance mitochondrial tubules using **Sato tubeness filtering**
4. Compute a base threshold (Otsu or robust MAD-based threshold)
5. Apply **hysteresis thresholding** to build an initial mitochondrial mask
6. Morphological cleanup:
   - Remove small objects
   - Opening and closing operations
7. Apply **strict shape filtering**:
   - Keep elongated structures
   - Remove small spherical blobs
8. Generate final **3D mitochondrial mask**
9. Perform **3D skeletonization** of the mitochondrial network
10. Extract mitochondrial graph metrics
11. Save preview panels and QC storyboard

![TOM20](../Flowcharts/4_Tom20.jpg.jpg)

#### The Outputs Produced for this specific module:
- **3D mitochondrial mask**
  - Binary segmentation of mitochondrial structures
- **3D mitochondrial skeleton**
  - Graph representation of mitochondrial network
- **Network topology metrics**
  - Skeleton voxel count
  - Node count
  - Link count
  - Endpoints
  - Junctions
- **Morphological metrics**
  - Mitochondrial body voxel count
  - Surface/perimeter voxels
  - Number of mitochondrial components
  - Skeleton length metrics
- **Graph metrics**
  - Total network length (µm)
  - Mean edge length (µm)
- **Preview/QC images**
  - Raw TOM20 projection
  - Tubeness-enhanced projection
  - Initial mask
  - Final mask
  - Skeleton overlay
  - Graph node visualization
  - Full storyboard summarizing mitochondrial segmentation and topology

## 4) SOX2 Workflow (Per-nucleus Intensity + Bright-Voxel Metrics)
This module computes **per-nucleus SOX2 intensity** features by masking the SOX2 channel with the DAPI-derived nuclei mask/labels.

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

![SOX2](../Flowcharts/2_SOX2.jpg)

#### The Outputs Produced for this specific module:
- **Per-nucleus SOX2 metrics**
  - Mean / Max / Sum intensity (within each nucleus)
  - Bright voxel count (per nucleus)
  - Bright fraction (bright voxels / total voxels in nucleus)
  - QC flags (if used)
- **Aggregate statistics** (image-level summary derived from per-nucleus data)
  - e.g., mean/median across nuclei, distributions, counts, etc. (as implemented)