# Immunocytochemistry (ICC) 

## NESC Marker Analysis Pipelines

This section contains the **analysis pipelines for immunocytochemistry (ICC) data** of **neuroepithelial stem cells (NESCs)** in the context of **cellular senescence and aging**.

Each subfolder corresponds to a **specific marker combination**, targeting either **stemness**, **senescence-associated phenotypes**, or **cellular stress responses** (e.g. DNA damage, nuclear envelope alterations, proliferation arrest).

## Repository structure

Each analysis folder is **self-contained** and includes:
- a 'main.py' entry point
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


## Summary
These pipelines provide a **fully automated, modular framework** for quantitative analysis of several markers. And are suitable for **high-throughput, reproducible microscopy analysis** across large datasets.