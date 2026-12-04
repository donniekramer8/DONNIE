# TCGA-SKCM external validation

DONNIE applied to the diagnostic H&E slides of TCGA skin cutaneous melanoma (TCGA-SKCM), for two
analyses:

1. **Cell-type agreement with bulk RNA**: DONNIE-predicted cell-type fractions vs CIBERSORTx (LM22)
   deconvolution of the same tumour's RNA-seq (`09_cibersort_comparison.ipynb`).
2. **CD8–cancer proximity and survival**: the percentage of predicted cancer cells with a predicted
   CD8 T cell within 50 µm, against survival (`10_proximity_survival.ipynb`).

## Run order

| step | environment | what | output (under `TCGA_ROOT`) |
|---|---|---|---|
| `01_download.py` | main | DX slide images and STAR-Counts RNA-seq from the GDC (gdc-client) | `slides_svs/`, `rnaseq_star_counts/`, `rnaseq_index.csv` |
| `02_build_slide_table.py` | main | one row per DX slide: sample it was cut from, slide type, stage, DTS, OS, OBS, age, sex | `tcga_skcm_dx_slides.csv` / `.xlsx` |
| `03_build_tpm_matrix.py` | main | TPM mixture file, one tumour sample per patient | `tpm_mixture.txt`, `rnaseq_sample_map.csv` |
| CIBERSORTx (web) | — | see below | `CIBERSORTx_Adjusted.txt` |
| `04_wsi_inference.py` | main (GPU) | DONNIE on every slide → 22-channel OME-TIFF | `donnie_predictions/*.ome.tiff`, `inference_cropped.csv` |
| `05_segment_nuclei.py` | stardist | StarDist nuclei on the predicted DAPI channel | `donnie_predictions/stardist_segmentation/*.geojson` |
| `06_measure_cells.py` | main | mean marker intensity per cell (nucleus or 5 px ring) | `cellular_data/*.parquet` |
| `07_assign_clusters.py` | main (GPU) | CODEX cluster label per cell (frozen scaler + PCA + 15-NN vote) | `cluster_assignments/*.parquet` |
| `08_slide_features.py` | main | per-slide cluster counts, % CD8, % cancer within 50 µm of a CD8 cell | `slide_features.csv` |
| `09_cibersort_comparison.ipynb` | main | analysis 1 | — |
| `10_proximity_survival.ipynb` | main | analysis 2 | — |

Run every step from this folder. Paths are set once in `tcga_config.py`: `TCGA_ROOT` (all
TCGA data), `CODEX_ROOT` (the CODEX dataset), and `CODEX_CLUSTERS_CSV` (cluster labels of the CODEX
ground-truth skin cells, written by `eval/CODEX/9_UMAP_clustering_heatmaps.ipynb`). Each processing
step skips slides whose output already exists, so it can be interrupted and resumed.

```bash
python 01_download.py
python 02_build_slide_table.py
python 03_build_tpm_matrix.py
python 04_wsi_inference.py <TCGA_ROOT>/slides_svs <TCGA_ROOT>/donnie_predictions \
    --model checkpoints/sep-22_pwu_all_codex.pth --batch_size 64
conda activate stardist_gpu && python 05_segment_nuclei.py && conda deactivate
python 06_measure_cells.py
python 07_assign_clusters.py
python 08_slide_features.py
```

### Requirements beyond the main environment

- [gdc-client](https://gdc.cancer.gov/access-data/gdc-data-transfer-tool) on `PATH`. All data used
  here is open access.
- `lifelines` and `openpyxl` (survival analysis, Excel export).
- A CIBERSORTx account (https://cibersortx.stanford.edu). Run *Impute Cell Fractions* on
  `tpm_mixture.txt` with: signature matrix **LM22**, **absolute mode**, **B-mode batch correction**,
  **100 permutations**, quantile normalisation **disabled**. Save the `*_Adjusted.txt` result as
  `CIBERSORTx_Adjusted.txt`. Profiles with deconvolution p ≥ 0.05 are excluded in the analysis.

### Memory limit during inference

`04_wsi_inference.py` holds the whole downscaled slide and its 22-channel output in RAM (workstation that ran on manuscript had 128 GB). Before each
slide it estimates the peak memory and compares it with 85% of the available RAM
(`--memory_fraction`). A slide that would not fit is cropped rather than skipped:

1. Tissue is found on the slide's lowest-resolution pyramid level (green channel < 170, the same
   threshold used to skip background tiles).
2. If the tissue's bounding box fits the memory budget, the crop is that box and all tissue is kept.
3. Otherwise the crop keeps the bounding box's aspect ratio, is shrunk to the largest area that
   fits, and is placed where it contains the most tissue (ties go to the position closest to the
   tissue's centre of mass). For one contiguous piece of tissue this centres the crop on it; for
   scattered fragments it avoids the empty space between them.

The crop is cut out before any pixels are decoded, so only the cropped region is held in RAM. All
later steps work in the cropped image's coordinates. Each cropped slide is listed in
`inference_cropped.csv` with its crop box (level-0 pixels of the source slide), the percentage of
the slide's tissue it keeps, and the estimated peak memory before and after cropping. Cell
fractions and proximity for a cropped slide describe the cropped region only.

With `--no_crop`, slides that would not fit are skipped instead and listed in
`inference_skipped.csv`. Run that way on a 128 GB workstation, 318 of the 475 DX slides could be
predicted without cropping; the largest slides were the ones missing.

## Key definitions

**Slide type.** Each DX slide's file name carries a sample code (`-01Z` primary, `-06Z`
metastasis) that often does not describe the tissue on the slide. Slide type is instead taken from
TCGA's biospecimen `diagnostic_slides` table, which records the sample each FFPE slide was cut from
(sample code 01 = primary tumour, 06/07 = metastasis).

**Survival clock.** Overall survival (OS) runs from initial diagnosis, but the tumour submitted to
TCGA was often collected later; DTS is the number of days from diagnosis to that tumour. Survival is
counted from when the imaged tissue was collected: OS when DTS = 0, and OBS = OS − DTS when DTS > 0
and the slide type matches the submitted tumour type. Slides whose tissue cannot be dated are
excluded (rules in `10_proximity_survival.ipynb`).

**Same-specimen comparison.** In the CIBERSORTx analysis, a slide is used only when the sample it was
cut from is the sample that was RNA-sequenced.

**Cell populations** (from the CODEX ground-truth marker profiles; checked in `08_slide_features.py`):
cancer cells = clusters 0, 4, 7, 10, 13 (the five highest-SOX10 clusters); CD8 T cells = cluster 2.
