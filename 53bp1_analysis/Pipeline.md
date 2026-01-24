# DAPI + 53BP1 + Nestin Analysis Pipeline 

This workflow implements a combined image-analysis pipeline for microscopy stacks that contain these **three channels**:
- **DAPI** (nuclei segmentation + nucleus metrics)
- **53BP1** (foci detection + foci-per-nucleus metrics)
- **Nestin** (2D + 3D filament/region metrics + skeleton graph metrics)

## What this pipeline does

### High-level logic 
The pipeline iterates over microscopy **stacks** and then over **images within each stack**, extracts the 3 channels, creates a projection (max/mean/median depending on your choice), and then runs three channel-specific workflows: **DAPI**, **53BP1**, **Nestin**. :contentReference[oaicite:4]{index=4}

### Outputs (typical)
At the end, you should have:
- **Per-nucleus table** (nucleus ID, 2D/3D morphology, intensity metrics, etc.)
- **Per-nucleus foci table** (53BP1 peaks/foci counts per nucleus, foci intensities, QC flags)
- **Nestin 2D metrics** (area/coverage, region stats, intensity/texture metrics if used)
- **Nestin 3D metrics** (volumes, region separation stats)
- **Nestin skeleton/graph metrics** (branch counts, lengths, connectivity stats)
- **Preview images / QC overlays** per module (segmentation overlays, foci overlays, masks/skeletons)

> Exact filenames and folder names depend on your implementation, but the diagrams define the core steps and what should be saved.

![Pipeline overview](/Flowcharts/1_53BP1_analysis.jpg)

## Input data assumptions

### Required
- A multichannel microscopy stack that contains at least:
  - DAPI channel
  - 53BP1 channel
  - Nestin channel
- Z-stacks are expected for 3D steps (DAPI 3D volume + Nestin 3D). :contentReference[oaicite:5]{index=5} :contentReference[oaicite:6]{index=6}

### Expected format
- The overview diagram assumes stack handling in **CZYX** ordering (or conversion to it). :contentReference[oaicite:7]{index=7}  
- The DAPI workflow explicitly starts from **Extract DAPI_ZYX**. :contentReference[oaicite:8]{index=8}  
- The pipeline extracts **3 channels: DAPI, 53BP1, Nestin**. :contentReference[oaicite:9]{index=9}  

---

## Pipeline steps in detail

## 1) Stack loop and image loop (or field loop)
1. Load a stack.
2. Check whether the stack contains images.
3. Extract three channels (DAPI, 53BP1, Nestin).
4. Create a projection (Max/Mean/Median) for 2D-based steps and previews.
5. Run the per-channel workflows.
6. Continue until no stacks remain. :contentReference[oaicite:10]{index=10}  

This is the "orchestration layer" that calls the three modules below.

---

## 2) DAPI workflow (nuclei segmentation + 2D/3D metrics)
The DAPI branch is responsible for **nucleus detection/segmentation** and generating a **label image** that can be used to assign foci to nuclei.

Steps (as in the DAPI diagram): :contentReference[oaicite:11]{index=11}
1. Extract DAPI in ZYX order.
2. Normalize to uint8.
3. Max intensity projection.
4. Segment nuclei with **Cellpose** (model: `cyto3`).
5. Obtain nucleus label image.
6. If no nuclei found → stop DAPI branch for that image.
7. If nuclei found:
   - Count nuclei
   - Expand to 3D and repeat over Z-stack (construct 3D DAPI mask)
   - Compute 2D metrics and 3D volume
8. Save previews:
   - DAPI overlay
   - Raw channel preview

**Key artifact produced by this module**
- A nucleus label map / mask used downstream for:
  - Assigning 53BP1 foci to nuclei
  - Normalizing foci counts per nucleus

---

## 3) 53BP1 workflow (foci detection + filtering + per-nucleus metrics)
The 53BP1 branch detects foci using filtering + peak detection, then counts foci and stores per-nucleus foci metrics. :contentReference[oaicite:12]{index=12}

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

---

## 4) Nestin workflow (2D + 3D + skeleton graph metrics)
Nestin is analyzed in **two branches**: a 2D projection workflow and a 3D full-stack workflow, then combined into a single Nestin metrics output. :contentReference[oaicite:13]{index=13}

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
- Nestin metrics are combined: **2D + 3D** into a single result table/artifact. :contentReference[oaicite:14]{index=14}  

---

## How to run (example)
Adjust this section to your actual CLI / scripts.

### Option A: Run the full pipeline
```bash
python main_pipeline.py \
  --input /path/to/input \
  --output /path/to/output \
  --projection max
