# Aging

## NESC Marker Analysis Pipelines

This repository contains **analysis pipelines for immunocytochemistry (ICC) data** of **neuroepithelial stem cells (NESCs)** in the context of **cellular senescence and aging**.

Each subfolder corresponds to a **specific marker or marker combination**, targeting either **stemness**, **senescence-associated phenotypes**, or **cellular stress responses** (e.g. DNA damage, nuclear envelope alterations, proliferation arrest).

## Repository structure


Each analysis folder is **self-contained** and includes:
- a `main.py` entry point
- marker-specific analysis modules
- shared helpers for I/O, preprocessing, and plotting

## Biological scope

The pipelines focus on two main biological axes:

### Stemness and cell identity
Markers include:
- NESTIN
- FOXA1 / FOXA2
- SOX2 (if present in specific datasets)

### Cellular Senescence phenotypes
Markers include:
- **53BP1**, **γH2AX** → DNA damage foci
- **Lamin B1** → nuclear envelope integrity and senescence-associated loss
- **KI67, CC3** → proliferation & apoptosis respectively
- **TOM20** → mitochondrial content and morphology

All analyses are performed at the **single-cell level**.

## Folder-level overview

### `53bp1_analysis/`
DNA damage foci analysis pipeline.

Includes:
- nucleus segmentation from DAPI
- optional 3D deconvolution (if needed)
- 53BP1 foci detection and quantification
- per-cell foci counts and intensity metrics

Scripts:
- `dapi.py` - nuclear segmentation
- `foci.py` — foci detection & filtering
- `nestin.py` — stem cell identity
- `deconv3d.py` — 3D preprocessing
- `main.py` — pipeline orchestration

### `h2ax_analysis/`
γH2AX-based DNA damage analysis.

Focuses on:
- foci-based damage quantification
- per-nucleus intensity and foci metrics
- comparison across passages / conditions

Scripts:
- `dapi.py` - nuclear segmentation
- `h2ax.py` — foci detection & filtering
- `sox2.py` — stem cell identity
- `p21.py` — cell-cycle arrest readout
- `deconv3d.py` — 3D preprocessing
- `main.py` — pipeline orchestration

### `foxa1_laminb1_analysis/`
Combined **cell identity + senescence** readout.

Includes:
- FOXA1 (or FOXA2) intensity for lineage identity
- Lamin B1 rim intensity and **rim thickness** measurements
- robust handling of partial nuclear rims

This pipeline is optimized for detecting:
- Lamin B1 loss
- nuclear envelope alterations associated with senescence

Scripts:
- `dapi.py` - nuclear segmentation
- `foxa2.py` — ventral midbrain identity
- `sox2.py` — stem cell identity
- `laminb1.py` — structural nuclear senescence
- `main.py` — pipeline orchestration

### `ki67_cc3_analysis/`
Cell cycle and apoptosis analysis.

Includes:
- KI67 positivity (proliferation)
- CC3 positivity (apoptosis)
- per-cell classification and percentage readouts

Scripts:
- `dapi.py` - nuclear segmentation
- `sox2.py` — stem cell identity
- `cc3.py` — apoptosis 
- `ki67.py` — proliferation
- `main.py` — pipeline orchestration

### `tom20_analysis/`
Mitochondrial analysis pipeline.

Includes:
- TOM20 intensity and morphology
- optional skeletonization / network metrics
- cell-level mitochondrial content readouts

Scripts:
- `dapi.py` - nuclear segmentation
- `sox2.py` — stem cell identity
- `tom20.py` — mitochondrial content and organization
- `main.py` — pipeline orchestration

## General Workflow

### Inputs

Typical inputs:
- ND2 or TIFF microscopy stacks
- Multi-channel fluorescence images
- At minimum: **DAPI** channel for nuclear segmentation

Channel order and marker-channel mapping are handled **inside each analysis folder**.

### Outputs

Each pipeline produces:
- **Per-cell CSV files**
- **Summary CSVs** (per image / condition / cell line)
- **QC overlays** (segmentation, foci, rims)
- **Publication-ready figures** (distributions, comparisons)

Common per-cell metrics:
- nuclear area and shape
- marker intensities (raw and normalized)
- foci counts (if applicable)
- Lamin B1 rim thickness (µm)
- % positive cells per marker

![Pipeline overview](Flowcharts/General_Analysis_Workflow.jpg)

### Running an analysis

Example:
```bash
python Aging/53bp1_analysis/main.py \
  --input /path/to/images \
  --output /path/to/output_dir


