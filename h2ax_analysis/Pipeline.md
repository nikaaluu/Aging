# DAPI + γH2AX + p21 + SOX2 Analysis Pipeline 

This repository contains a modular, automated image analysis pipeline for **multiplex immunofluorescence microscopy data**, designed for robust, per-cell and per-nucleus quantification across multi-channel 3D image stacks.

The pipeline operates on **CZYX-formatted image stacks** and supports parallel analysis of multiple biological markers, including **DAPI, γH2AX, p21, and SOX2**.

This workflow implements a combined image-analysis pipeline for microscopy stacks that contain these **three channels**:
- **DAPI** (nuclei segmentation + nucleus metrics)
- **γH2AX** (foci detection + foci-per-nucleus metrics)
- **Nestin** (2D + 3D filament/region metrics + skeleton graph metrics)

## Pipeline Overview

The analysis is organized as a **nested loop structure**, iterating over stacks and images while applying marker-specific workflows.

<p align="center">
  <img src="Flowcharts/1_pipeline_overview.jpg" width="900">
</p>

---

## Global Processing Logic

For each image stack:

1. Load stack in **CZYX format**
2. Extract required fluorescence channels
3. Generate intensity projections (max / mean / median)
4. Apply marker-specific analysis workflows
5. Aggregate per-image and per-stack metrics

---

## γH2AX / 53BP1 Foci Analysis Workflow

This workflow detects and quantifies **DNA damage foci** per nucleus using a robust, projection-based approach.

<p align="center">
  <img src="Flowcharts/2_53BP1_workflow.jpg" width="900">
</p>

### Key steps:
- Extract γH2AX 3D stack
- Background subtraction
- Difference-of-Gaussian (DoG) enhancement
- Maximum intensity projection
- Peak detection and centroid extraction
- Robust thresholding and peak validation
- Per-nucleus foci counting
- Export of foci metrics and visual previews

---

## p21 Intensity Analysis Workflow

This workflow quantifies **p21 expression levels** per nucleus using 3D intensity measurements.

<p align="center">
  <img src="Flowcharts/3_p21_workflow.jpg" width="900">
</p>

### Key steps:
- Extract p21 3D stack
- Intensity normalization
- Application of nuclei mask
- Per-nucleus intensity metrics:
  - Mean intensity
  - Maximum intensity
  - Sum intensity
- Bright-voxel counting
- Bright-fraction calculation
- Aggregated per-image and per-stack statistics

---

## DAPI Nuclei Segmentation Workflow

DAPI is used as the **primary nuclear segmentation channel** and provides the reference mask for all downstream analyses.

<p align="center">
  <img src="Flowcharts/4_dapi_workflow.jpg" width="900">
</p>

### Key steps:
- Extract DAPI ZYX stack
- Normalize to uint8
- Maximum intensity projection
- Nuclei segmentation using **Cellpose (cyto3 model)**
- Expansion to 3D across Z-stack
- Nuclei counting
- 2D and 3D nuclear metrics:
  - Area
  - Volume
- Export of segmentation overlays and previews

---

## SOX2 Intensity Analysis Workflow

This workflow quantifies **SOX2 expression** per nucleus in 3D.

<p align="center">
  <img src="Flowcharts/5_sox2_workflow.jpg" width="900">
</p>

### Key steps:
- Extract SOX2 3D stack
- Intensity normalization
- Application of nuclei mask
- Per-nucleus intensity metrics:
  - Mean intensity
  - Maximum intensity
  - Sum intensity
- Bright-voxel counting
- Bright-fraction calculation
- Aggregation of per-image statistics

---

## Output

The pipeline produces:

- Per-nucleus CSV files with continuous quantitative metrics
- Per-image and per-stack summary statistics
- Quality-control preview images:
  - Raw channels
  - Segmentation overlays
  - Foci detection overlays

All outputs are organized hierarchically by **stack → image → marker**.

---

## Design Principles

- Fully automated, batch-processable workflow
- Marker-specific logic with shared segmentation backbone
- Robust to partial signal, variable staining, and uneven illumination
- Designed for reproducible, quantitative microscopy analysis

---

## Notes

- The pipeline assumes consistent channel ordering across stacks.
- DAPI segmentation is performed once per image and reused across all marker workflows.
- Projection-based and 3D-aware measurements are combined to maximize robustness.

---

## Citation

If you use this pipeline in academic work, please cite appropriately or contact the authors for collaboration.

