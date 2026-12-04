# DONNIE: H&E → IF prediction with pix2pix + ConvNeXt

Source code and analysis notebooks accompanying our paper on our H&E destaining method that
retains antigenicity, allowing immunofluorescence (IF) imaging to be performed on the same section after
H&E has already been imaged.

- **Want to run the model on your own H&E?** Start with the [Quick start](#quick-start-run-the-model-on-your-own-he).
- **Reproducing the paper analyses?** See [Manuscript details](#manuscript-details).

https://github.com/user-attachments/assets/365e0ede-de65-408f-90b8-c61c84f633fc

---

## Quick start: run the model on your own H&E

The CODEX model predicts [CODEX immunofluorescence channels](#4-output-channels) from an H&E image and writes them as a
multi-channel OME-TIFF that opens in QuPath. No changes to `src/config.py` are needed. Note: the trained CODEX model is meant to be used on meloma H&Es only and is not validated on any other tissue type.

### 1. Install

```bash
git clone https://github.com/donniekramer8/DONNIE.git
cd DONNIE
conda env create -f environment.yml
conda activate pix2pix_convnext
```

Reading `.ndpi` and `.svs` slides also needs the system libvips library (on Debian/Ubuntu:
`sudo apt install libvips libvips-dev`).

### 2. Download the model weights

Download `sep-22_pwu_all_codex.pth` from the
[model checkpoints folder on OneDrive](https://livejohnshopkins-my.sharepoint.com/:f:/g/personal/dkrame15_jh_edu/IgBMsusrBdo9TZJqafchJYZLAamcxVkLKL2T8Fo7pfj95Ys?e=9gBy5U)
and put it in `checkpoints/`:

```bash
mkdir -p checkpoints
mv ~/Downloads/sep-22_pwu_all_codex.pth checkpoints/
```

The weights are for non-commercial research use only ([license](#license-and-citation)).

### 3. Run

```bash
python src/wsi_inference.py my_slide.ndpi predictions/my_slide.ome.tiff \
    --model checkpoints/sep-22_pwu_all_codex.pth --batch_size 32
```

- **Input:** `.ndpi`, `.svs`, `.tif`/`.tiff`, or an ordinary image such as `.png` or `.jpg`. The whole image
  is loaded into memory, so whole slides need plenty of RAM. A GPU is used if one is available; CPU works
  but is slow.
- **Resolution:** the model was trained on 20x H&E (0.4416 µm/px), so give it H&E at about that
  resolution. For a 20x scan, use the default `--level 0`. For a 40x scan, pick the pyramid level that is
  downsampled 2× (`--level 1` on most NDPI files), or downsample the image to about 0.44 µm/px yourself
  and pass it as a TIFF.
- **Pixel size:** set `--physical_size` to the input's pixel size in µm so the OME-TIFF has the right
  scale (default 0.4416).
- **Background:** tiles without tissue are skipped using a tissue mask, and a preview of the mask is saved
  to a `qc/` folder next to the output. If faint tissue is being skipped, add `--no_tissue_mask`.

The CODEX model was trained on H&E from melanoma tissue microarrays. How well it does on other tissue
types, scanners or staining protocols has not been tested.

### 4. Output channels

The output has 30 uint8 channels in the order below. The file doesn't store channel names, so QuPath shows
them as "Channel 1" to "Channel 30" (channel 0 below is QuPath's Channel 1). The paper analyzes 22 of
them; the 8 marked † are predicted but were not used in any analysis due to low abundance or abnormal staining quality.

| Ch | Marker | Ch | Marker | Ch | Marker |
|---|---|---|---|---|---|
| 0 | DAPI | 10 | CD56 † | 20 | CD40 † |
| 1 | Ki67 | 11 | CD15 | 21 | CD14 |
| 2 | CD20 | 12 | CD11c | 22 | Pan-Cytokeratin |
| 3 | FOXP3 | 13 | CD31 | 23 | HLA-DR † |
| 4 | IFNG | 14 | CD45 † | 24 | CD141 |
| 5 | HLA-A | 15 | CD45RO † | 25 | TCF-1 † |
| 6 | PD-1 | 16 | Glucagon † | 26 | E-cadherin † |
| 7 | Granzyme B | 17 | CD3e | 27 | CD68 |
| 8 | EpCAM | 18 | CD8 | 28 | SOX10 |
| 9 | CD4 | 19 | SMA | 29 | Collagen IV |

---

## Manuscript details

Everything below documents the analyses in the paper: how the training data were built, how the models
were trained and evaluated, and which notebook produces each figure. None of it is needed to run the model
on your own images.

The repository covers three analyses:

- **Experiment 1: pancreas, 4-plex IF.** Two identically trained models, one on H&E imaged *before* the
  IF round ("H&E-first", or "direct") and one on H&E imaged *after* it ("H&E-second", or "postHE"), are
  compared on a held-out section.
- **Experiment 2: melanoma TMAs, multiplex CODEX.** The same approach scaled up to the 22 melanoma-relevant markers of a 30-marker CODEX panel.
- **TCGA-SKCM.** The CODEX model applied to TCGA melanoma diagnostic slides, compared with bulk RNA-seq
  deconvolution and with survival.

The imaging data are not included in this repository.

### Contents

- [Repository layout](#repository-layout)
- [Data](#data)
- [Environment setup](#environment-setup)
- [Method summary](#method-summary)
  - [Configuration](#configuration)
  - [CODEX channels: 30 predicted, 22 analyzed](#codex-channels-30-predicted-22-analyzed)
- [Model checkpoints](#model-checkpoints)
- [Experiment 1: pancreas, H&E-first vs. H&E-second](#experiment-1-pancreas-he-first-vs-he-second)
- [Experiment 2: CODEX melanoma TMA](#experiment-2-codex-melanoma-tma)
- [Masked-channel training](#masked-channel-training)
- [TCGA-SKCM](#tcga-skcm)
- [Figure → notebook → CSV → plot script](#figure--notebook--csv--plot-script)
- [Notebook index](#notebook-index)
- [Reproducibility notes](#reproducibility-notes)
- [License and citation](#license-and-citation)

---

## Repository layout

```
DONNIE/
├── environment.yml               # main conda env (pix2pix_convnext)
├── stardist_gpu_env.yml          # StarDist conda env (stardist_gpu)
│
├── src/                          # training and inference code
│   ├── config.py                 # training and model settings, edited per experiment
│   ├── model.py                  # generators and PatchGAN discriminators
│   ├── dataset.py                # paired H&E/IF dataset, read from split CSVs
│   ├── train.py                  # training
│   ├── train_masked.py           # training with the marker panel split into smaller groups
│   ├── inference.py              # tile-level inference over a test CSV
│   ├── wsi_inference.py          # whole-slide / TMA-core inference (command line)
│   ├── wsi_inference_batch_save_ds.py   # batch inference over a folder of slides
│   └── utils.py                  # stain deconvolution and tissue-mask helpers
│
├── data/                         # dataset construction (run these first)
│   ├── util.py                   # slide reading and registration helpers for these notebooks
│   ├── 0_align_IF_to_HE.ipynb
│   ├── 1_make_training_tiles.ipynb
│   └── 2_make_training_splits.ipynb
│
├── eval/
│   ├── pancreas_destain/         # Experiment 1
│   ├── CODEX/                    # Experiment 2
│   │   ├── functions.py
│   │   ├── predict_on_TMAs.sh
│   │   ├── masked_channel_experiment/
│   │   └── matlab_plots/         # MATLAB figure scripts and rendered SVGs
│   ├── TCGA_SKCM/                # TCGA-SKCM pipeline (has its own README)
│   ├── make_gt_pred_RGB_images.ipynb
│   ├── make_ome_tif_HE_IF.ipynb
│   └── make_ome_tif_from_tif.ipynb
│
└── tests/                        # CPU checks for train_masked.py
```

---

## Data

The imaging data (H&E whole-slide images, CODEX and IF images, training tiles and per-cell tables) are not
included. The notebooks expect the layouts below. Paths in the notebooks and scripts are written with
placeholders; replace them with the locations on your system:

| Placeholder | Points to |
|---|---|
| `<CODEX_ROOT>` | the CODEX dataset (layout below) |
| `<PANCREAS_ROOT>` | the pancreas sections (layout below) |
| `<FIGURES_DIR>` | where the analysis notebooks write figure CSVs and panels, and where the MATLAB scripts read them |
| `<OUTPUT_DIR>` | intermediate outputs |
| `<TCGA_ROOT>` | TCGA-SKCM inputs and outputs |
| `<DATA_DIR>`, `<TILES_DIR>`, `<SLIDE_DIR>` | example inputs in a few utility notebooks |

The TCGA pipeline sets all its paths in one place,
[`eval/TCGA_SKCM/tcga_config.py`](eval/TCGA_SKCM/tcga_config.py).

**Pancreas (Experiment 1).** Three serial sections, `SNP032_52`, `SNP032_53` and `SNP032_55`:

```
<PANCREAS_ROOT>/SNP032_<sec>/
├── *.ndpi                                   # H&E whole-slide image
└── alignment/
    ├── IF_aligned.tif                       # IF registered into H&E space (uint16)
    ├── IF_aligned_scaled_uint8.tif          # ...rescaled to uint8
    ├── training_data/
    │   ├── train/{HE/*.png, IF/*.npy}       # 256 px paired tiles
    │   ├── val/{HE/*.png, IF/*.npy}
    │   ├── splits/{train,val,test}.csv      # <- what train.py reads
    │   └── TA_used_for_points/TA.tif        # train/val/test region mask
    └── model_predictions/...                # wsi_inference.py output and QuPath ROI geojson
```

IF channel order for pancreas is **`[DAPI, CPA, GCG, INS]`**.

**CODEX (Experiment 2).** Melanoma TMAs `TMA_1665` and `TMA_1666` (training) and `TMA_1667` (held-out
test):

```
<CODEX_ROOT>/
├── H&E/TMA_166*.ndpi
├── CODEX/TMA_166*_Melanoma_Scan1.qptiff
├── codex channel tag info.xlsx              # 30 marker names, in channel order
├── TMA info/Recent_Melanoma_*_Clinical_Table_*.xlsx
└── testing_data/TMA_1667_individual_cores_aligned/
    ├── HE/                                  # per-core H&E
    ├── IF/                                  # per-core ground-truth CODEX
    ├── pix2pix_convnext/                    # per-core predictions
    ├── HEX/                                 # HEX baseline predictions
    ├── stardist/{nuc_masks,cyto_masks}/     # StarDist segmentations
    └── csv_cellular_data/                   # per-cell measurement tables
```

---

## Environment setup

Two conda environments are used. Everything runs in the main environment except StarDist nucleus
segmentation, which needs TensorFlow and has its own environment.

```bash
# Main environment: training, inference, tiling, and all analysis except StarDist
conda env create -f environment.yml          # creates: pix2pix_convnext
conda activate pix2pix_convnext

# StarDist environment: nucleus segmentation only
conda env create -f stardist_gpu_env.yml     # creates: stardist_gpu
conda activate stardist_gpu
```

| Environment | Python | Key packages | Used by |
|---|---|---|---|
| `pix2pix_convnext` | 3.9 | torch 2.3.1+cu121, torchvision 0.18.1, timm 1.0.15, pyvips 3.0.0, openslide-python 1.4.2, tifffile, opencv, scikit-image 0.24, scanpy 1.10.3, umap-learn | `src/`, `data/`, most of `eval/` |
| `stardist_gpu` | 3.11 | tensorflow[and-cuda] 2.15.1 (installs CUDA 12 and cuDNN from pip), stardist 0.9.1 | StarDist steps, marked `stardist` in the [notebook index](#notebook-index) |

- **pyvips needs the system libvips library**, which conda does not always install. On Debian/Ubuntu:
  `sudo apt install libvips libvips-dev`. It is used to read `.ndpi`/`.svs` slides and to write pyramidal
  OME-TIFFs.
- The MATLAB scripts in `eval/CODEX/matlab_plots/` only draw figures from CSVs written by the Python
  notebooks. MATLAB is not needed to reproduce any number.

---

## Method summary

Full methods are in the paper. In brief, a conditional GAN (pix2pix) maps an RGB H&E tile to a
multi-channel IF tile. The generator is a U-Net whose encoder is an **ImageNet-pretrained ConvNeXt-Base**;
the discriminator is a PatchGAN conditioned on the H&E input.

| Component | Setting |
|---|---|
| Generator | `Pix2PixGenerator_convnext_base` (`src/model.py`) |
| Encoder | ConvNeXt-Base, ImageNet-1k pretrained (`features[0..7]`) |
| Decoder | bilinear upsample → 3×3 conv → GroupNorm(32) → GELU, with skip concatenations |
| Output head | `Conv2d(128, N_CHANNELS, 3)` → `tanh` |
| Discriminator | `PatchGANDiscriminator256`, input `3 + N_CHANNELS` channels |
| Tile size | 256 × 256 |
| Loss | `BCEWithLogitsLoss` (adversarial) + **λ = 100** × L1 |
| Optimizer | Adam, lr 1e-4, betas (0.5, 0.999), for both G and D |
| LR schedule | constant for the first `EPOCHS // 2`, then linear decay to 0 |
| Batch size | 16 |
| Model selection | best **validation L1** |
| H&E normalization | ImageNet mean/std. Stain normalization is implemented but **off** (`MACENKO = False`) |
| Augmentation | synchronized horizontal/vertical flips (H&E + IF); ColorJitter on H&E only |
| Target scaling | IF scaled to **[-1, 1]** to match the generator's `tanh` output |

`src/model.py` also contains `convnext_tiny`, `convnext_large` and a plain `UNetGenerator256`. The plain
U-Net is the ablation in
[`6_compare_conv_to_unet_pix2pix.ipynb`](eval/CODEX/6_compare_conv_to_unet_pix2pix.ipynb); the tiny and
large variants are not used in the paper.

### Configuration

Training and model settings are read from [`src/config.py`](src/config.py). Edit it before each run.

| Field | Meaning | Pancreas | CODEX |
|---|---|---|---|
| `GENERATOR_MODEL` | generator class | `'convnext_base'` | `'convnext_base'` |
| `IMAGE_SIZE` | tile size; also selects the discriminator | `256` | `256` |
| `CHANNELS_TO_PREDICT` | IF channels to train on (empty = all 30); sets `N_CHANNELS` | `[0, 1, 2, 3]` | see [below](#codex-channels-30-predicted-22-analyzed) |
| `TRAIN_CSV` / `VAL_CSV` / `TEST_CSV` | split files with `HE_path` and `IF_path` columns | from `data/2` | from `data/2` |
| `CHECKPOINT_DIR` | where `train.py` writes | `checkpoints` | `checkpoints` |
| `RESUME_CHECKPOINT` | checkpoint to resume from; `None` to start fresh | `None` | `None` |
| `CHECKPOINT_PATH` | checkpoint loaded by `inference.py` | see [checkpoints](#model-checkpoints) | see [checkpoints](#model-checkpoints) |
| `INFER_OUTPUT_DIR` | where `inference.py` writes `.npy` predictions | your path | your path |
| `BATCH_SIZE`, `LEARNING_RATE`, `EPOCHS`, `NUM_WORKERS` | 16, 1e-4, 100, 16 | | |
| `MACENKO` | stain normalization; the `*_VECTOR_OD` entries are only used when it is on | `False` | `False` |

`inference.py` builds the model with `N_CHANNELS` from this file, so that value must match the checkpoint.
`wsi_inference.py` reads the channel count from the checkpoint itself.

### CODEX channels: 30 predicted, 22 analyzed

The CODEX panel has 30 markers, and the CODEX model in the paper predicts all 30. We analyze only the 22
markers relevant to melanoma. The other eight (CD56, CD45, CD45RO, Glucagon, CD40, HLA-DR, TCF-1 and
E-cadherin) are not used in any analysis due to low abundance or abnormal staining quality. `CHANNELS_TO_PREDICT` in `src/config.py` defaults to the indices
of the 22:

```python
CHANNELS_TO_PREDICT = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 17, 18, 19, 21, 22, 24, 27, 28, 29]
```

| Index | Marker | Index | Marker |
|---|---|---|---|
| 0 | DAPI | 12 | CD11c |
| 1 | Ki67 | 13 | CD31 |
| 2 | CD20 | 17 | CD3e |
| 3 | FOXP3 | 18 | CD8 |
| 4 | IFNG | 19 | SMA |
| 5 | HLA-A | 21 | CD14 |
| 6 | PD-1 | 22 | Pan-Cytokeratin |
| 7 | Granzyme B | 24 | CD141 |
| 8 | EpCAM | 27 | CD68 |
| 9 | CD4 | 28 | SOX10 |
| 11 | CD15 | 29 | Collagen IV |

- With this default, `train.py` trains a 22-channel model. Set it to `[]` to train on all 30 channels,
  as for the paper's model.
- `wsi_inference.py` writes every channel the checkpoint predicts (30 for the paper's model), whatever
  this setting is.
- The TCGA pipeline runs the 30-channel model and saves only these 22 channels.

---

## Model checkpoints

Trained weights are not stored in this repository; download them from the
[model checkpoints folder on OneDrive](https://livejohnshopkins-my.sharepoint.com/:f:/g/personal/dkrame15_jh_edu/IgBMsusrBdo9TZJqafchJYZLAamcxVkLKL2T8Fo7pfj95Ys?e=9gBy5U)
and put them in `checkpoints/`. The scripts and notebooks refer to these checkpoints by file name:

| Checkpoint | Generator | Output channels | Used for |
|---|---|---|---|
| `dec_13_pancreas_direct_half_sec53.pth` | convnext_base | 4 | Experiment 1, H&E-first ("direct") |
| `dec_16_epoch53_postHE_pancreas_half_sec_52.pth` | convnext_base | 4 | Experiment 1, H&E-second ("postHE") |
| `sep-22_pwu_all_codex.pth` | convnext_base | 30 | Experiment 2 and TCGA-SKCM |
| `oct-20_UNET_CODEX_30ch.pth` | plain U-Net (`UNet_no_convnext`) | 30 | Experiment 2, U-Net ablation |

Each checkpoint written by `train.py` stores the generator type (`generator_encoder`) with the weights, so
`inference.py` and `wsi_inference.py` build the matching architecture automatically.

---

## Experiment 1: pancreas, H&E-first vs. H&E-second

Four IF channels (DAPI, CPA, GCG, INS) on serial pancreas sections. The two models are trained identically
and differ **only** in whether their H&E was imaged before or after the IF round.

### Step 1: build paired tiles

Run [`data/1_make_training_tiles.ipynb`](data/1_make_training_tiles.ipynb) (main env). It:

1. Reads the H&E `.ndpi` and the IF image already registered into H&E space.
2. Computes a tissue mask with `get_TA_from_imHE(g_thresh=190, scale_factor=20, minPixels=5000)`.
3. **Holds out the left 40% of the slide as the test region** (`split_col = int(W * 0.4)`).
4. Assigns train vs. val on a **512 px checkerboard** (`np.random.seed(67)`, ~95% train / 5% val), then
   **dilates the val blocks by R = 256 px and removes any train pixels inside them**, so no train tile's
   receptive field overlaps a val tile.
5. Samples 50,000 train and 5,000 val points.
6. For each point, crops with a `buffer = 300 + 128` margin, runs **OpenCV dense-optical-flow elastic
   registration** of IF onto H&E to correct residual local misalignment, then computes a
   **hematoxylin-vs-DAPI nuclei IoU** and discards tiles below **IoU 0.3**.
7. Writes `train/HE/{slide}_{x}_{y}.png` + `train/IF/{slide}_{x}_{y}.npy` (and the same for `val/`), plus
   the region mask to `TA_used_for_points/TA.tif`.

### Step 2: write split CSVs

Run [`data/2_make_training_splits.ipynb`](data/2_make_training_splits.ipynb). It walks a paired
`HE/` + `IF/` directory, shuffles, splits **80% train / 20% val**, and writes
`splits/{train,val,test}.csv` with `HE_path` and `IF_path` columns.

`test_pct = 0` here because the test set is a **held-out third section** (`SNP032_55`), not a random split.

The end of `1_make_training_tiles.ipynb` can also write these CSVs from its own `train/` and `val/` output.
Use one route or the other, not both.

### Step 3: configure

In [`src/config.py`](src/config.py) set `CHANNELS_TO_PREDICT = [0, 1, 2, 3]` (4 channels),
`GENERATOR_MODEL = 'convnext_base'` and `IMAGE_SIZE = 256`, and point `TRAIN_CSV` / `VAL_CSV` at the CSVs
from Step 2.

### Step 4: train both models

```bash
conda activate pix2pix_convnext
python src/train.py        # once with the H&E-first tiles, once with the H&E-second tiles
```

`train.py` takes no arguments. It writes `checkpoints/best_pix2pix_checkpoint.pth` whenever validation L1
improves. Rename it after each run, since both runs write to the same file.

### Step 5: predict on the held-out section

```bash
python src/wsi_inference.py <SNP032_55_HE.ndpi> <out_direct.tif> \
    --model checkpoints/dec_13_pancreas_direct_half_sec53.pth \
    --overlap 0.2 --batch_size 32 --format ome --physical_size 0.4416

python src/wsi_inference.py <SNP032_55_HE.ndpi> <out_postHE.tif> \
    --model checkpoints/dec_16_epoch53_postHE_pancreas_half_sec_52.pth \
    --overlap 0.2 --batch_size 32 --format ome --physical_size 0.4416
```

### Step 6: quantify on islet ROIs

Run [`eval/pancreas_destain/islet_ROI_pearsonR.ipynb`](eval/pancreas_destain/islet_ROI_pearsonR.ipynb)
(main env). It:

1. Loads the ground-truth IF for `SNP032_55`, both predictions, and the H&E.
2. Loads **12 islet ROIs drawn in QuPath** from `12_selected_islet_ROI_coordinates.geojson`.
3. Rescales the uint16 ground truth to uint8 with per-channel ranges (`ranges` in the notebook) and
   corrects the ground-truth channel order (see [reproducibility notes](#reproducibility-notes)).
4. For each ROI, computes **per-channel Pearson r, SSIM and RMSE** for both models against the same
   ground truth.
5. Writes six CSVs: `islet_{pearsonR,ssim,rmse}_{direct,postHE}.csv`.
6. Renders per-channel islet crops (H&E, composite, DAPI, CPA, GCG, INS) for ground truth and both
   models.

In this notebook the prediction files are named `SNP032_Sec055_good_model.tif` (H&E-first model) and
`SNP032_Sec055_bad_model.tif` (H&E-second model). Both are scored the same way.

### Step 7: cell typing in the islet ROIs

1. [`dapi_segmentation_islet_ROIs.ipynb`](eval/pancreas_destain/dapi_segmentation_islet_ROIs.ipynb)
   (stardist env) segments nuclei from the ground-truth DAPI of each ROI with StarDist
   (`2D_versatile_fluo`) and writes one QuPath geojson per ROI.
2. [`test_ROI_celltyping.ipynb`](eval/pancreas_destain/test_ROI_celltyping.ipynb) (main env) adds a
   10 px ring around each nucleus, measures DAPI in the nucleus and CPA, GCG and INS in the ring for the
   ground truth and both models, and compares positive cells per ROI against the ground truth. It reuses
   the measurement helpers in `eval/CODEX/functions.py`, so cells are measured the same way in both
   experiments.

### Step 8: render the figures

[`eval/CODEX/matlab_plots/islet_barplot.m`](eval/CODEX/matlab_plots/islet_barplot.m) reads the CSVs from
Step 6 and draws the grouped bar plots (`islet_pearson_results_{pearsonR,RMSE,SSIM}.svg`); uncomment the
output line for each specific metric.

[`fig2_find_tiles_for_figure.ipynb`](eval/pancreas_destain/fig2_find_tiles_for_figure.ipynb) is used to
browse tiles and pick figure examples; it computes no metrics.

---

## Experiment 2: CODEX melanoma TMA

CODEX on melanoma TMAs. `TMA_1665` and `TMA_1666` are used for training; **`TMA_1667` is held out**
for all evaluation. Marker names come from `codex channel tag info.xlsx`.
[`02_train_test_patient_overlap.ipynb`](eval/CODEX/02_train_test_patient_overlap.ipynb) checks which
patients appear in both the training and the test TMAs.

### Step 1: register CODEX to H&E

Run [`data/0_align_IF_to_HE.ipynb`](data/0_align_IF_to_HE.ipynb) (main env). It exports the DAPI channel
and the H&E red channel at `ds = 2` for registration, records a per-TMA affine matrix (the matrices for
1665, 1666 and 1667 are in a markdown cell in the notebook), applies it to each channel, and rescales all
30 channels to uint8 with per-channel `[low, high]` ranges (`c_dict_1665`, `c_dict_1666`, `c_dict`).

### Step 2: tiles and splits

Same as Experiment 1: [`data/1_make_training_tiles.ipynb`](data/1_make_training_tiles.ipynb), then
[`data/2_make_training_splits.ipynb`](data/2_make_training_splits.ipynb).

### Step 3: configure and train

Set `CHANNELS_TO_PREDICT` in [`src/config.py`](src/config.py): `[]` for all 30 channels, as for the
paper's model, or the 22-marker default (see
[CODEX channels](#codex-channels-30-predicted-22-analyzed)). Then run `python src/train.py`.

### Step 4: predict on the held-out TMA cores

```bash
bash eval/CODEX/predict_on_TMAs.sh
```

Set the repository and data paths at the top of the script first. It runs `src/wsi_inference.py` on every
core with `--overlap 0.2 --batch_size 32`. The script has two model blocks: the main ConvNeXt model (the
default, written to `pix2pix_convnext/`) and the U-Net ablation (written to `UNET_pix2pix_CODEX_30ch/`).
When switching, change the checkpoint and the output folder together, so the two models' predictions stay
in separate folders.

Test tiles for the tile-level analyses are built by
[`make_HE_testing_tiles.ipynb`](eval/CODEX/make_HE_testing_tiles.ipynb): tissue mask from HSV saturation
with Otsu thresholding, a stride-1024 point grid, elastic registration at each point, and a nuclei IoU per
point, so that metrics are computed only where registration succeeded.

### Step 5: segment cells (StarDist environment)

```bash
conda activate stardist_gpu
```

- [`00_build_cells_dfs.ipynb`](eval/CODEX/00_build_cells_dfs.ipynb) is **the per-core pipeline used for
  the paper's figures.** It segments nuclei from **H&E** with
  `StarDist2D.from_pretrained('2D_versatile_he')`, dilates them by 5 px for a cytoplasmic ring
  (`dilate_nuclei` in `eval/CODEX/functions.py`), and builds `df_nuclear_{GT,pred}.csv` and
  `df_cytoplasm_{GT,pred}.csv` of per-cell mean intensities. Nuclear markers (DAPI, Ki67, FOXP3, TCF-1,
  SOX10) are read from the nucleus and all others from the ring. It labels each core `Skin` or
  `Control Tissue` from the clinical table and computes per-marker Pearson r and F1 between ground truth
  and prediction.
- [`1_make_nuclei_cyto_masks.ipynb`](eval/CODEX/1_make_nuclei_cyto_masks.ipynb) is the earlier tile-level
  version. It segments from **ground-truth DAPI** with `2D_versatile_fluo`.

### Step 6: analysis and figures (main environment)

Run the numbered notebooks in `eval/CODEX/`. The
[figure table](#figure--notebook--csv--plot-script) shows which notebook feeds which figure.

---

## Masked-channel training

[`src/train_masked.py`](src/train_masked.py) tests whether a model can be trained from several small
antibody panels instead of one large panel. The channels in `CHANNELS_TO_PREDICT` are split into `k` random
groups. Each H&E tile is paired once with each group per epoch, and the loss covers only that group's
channels. `k = 1` is the same as `train.py`. Validation always uses all channels, so runs with different `k`
are directly comparable.

```bash
python src/train_masked.py --k 2 --epochs 5 --run_dir experiments/masked_channels/k2

python eval/CODEX/masked_channel_experiment/eval_test_pearson.py \
    --runs experiments/masked_channels/k1 experiments/masked_channels/k2 experiments/masked_channels/k3 \
    --out experiments/masked_channels/test_pearson.csv
```

`eval_test_pearson.py` scores every saved epoch on the held-out `TMA_1667` skin cores (pixel-level
Pearson r per channel), with the full-panel model as a reference.
[`plot_results.ipynb`](eval/CODEX/masked_channel_experiment/plot_results.ipynb) plots validation L1 and
test Pearson r for each `k`. `python tests/test_masked_training.py` runs quick CPU checks of the masking
logic.

---

## TCGA-SKCM

[`eval/TCGA_SKCM/`](eval/TCGA_SKCM/README.md) applies the CODEX model to the diagnostic H&E slides of TCGA
skin cutaneous melanoma for two analyses:

1. Predicted cell-type fractions compared with CIBERSORTx (LM22) deconvolution of the same tumour's
   RNA-seq.
2. The percentage of predicted cancer cells with a predicted CD8 T cell within 50 µm, compared with
   survival.

The pipeline runs as numbered scripts, from download to slide-level features, followed by two analysis
notebooks. See [its README](eval/TCGA_SKCM/README.md) for the run order, requirements and definitions.

---

## Figure → notebook → CSV → plot script

Analysis notebooks compute metrics and write CSVs. The MATLAB scripts in `eval/CODEX/matlab_plots/` read
those CSVs and render the figure SVGs in `matlab_plots/svgs/`. All numbers come from the Python notebooks;
MATLAB only draws them.

| Result | Notebook | CSV produced | Plot script | SVG |
|---|---|---|---|---|
| Islet Pearson r / SSIM / RMSE, direct vs. postHE | `pancreas_destain/islet_ROI_pearsonR.ipynb` | `islet_{pearsonR,ssim,rmse}_{direct,postHE}.csv` | `islet_barplot.m` | `islet_pearson_results_{pearsonR,RMSE,SSIM}.svg` |
| Pixel- and cell-level Pearson r per marker | `8_final_pearsonR_plots.ipynb` | `pearsonR_skin_vs_TMA.csv`, `skin_barplot_cellular_mean_intensity_pearson_r.csv` | `pearsonR_CODEX.m` | `pixel_level_instensities_pearsonR.svg`, `cellular_pearson_R.svg`, `cell_counts_pearsonR.svg` |
| Lymphocyte detection F1 | `8_final_pearsonR_plots.ipynb` | `skin_cores_GT_vs_pred_counts_*.csv` | `F1_lymphocytes.m` | `lymphocyte_F1.svg` |
| F1 by cell-type subset | `figure3_f1_scores.ipynb` | `f1_scores_cell_type_subsets.csv` | `F1_panel_E.m` | `panel_E_statistics.svg` |
| Cell-type proportions, GT vs. predicted | `9_UMAP_clustering_heatmaps.ipynb` | `cell_type_proportions_GT_vs_pred.csv` | `cell_type_proportion.m` | `cell_type_proportions_scatterplot.svg` |
| Cluster proportions | `9_UMAP_clustering_heatmaps.ipynb` | `cluster_proportions.csv` | `make_cluster_proportions_barplot.m` | `{GT,pred}_cluster_proportions_bar_graph.svg` |
| Pearson r vs. pixel size | `9_1pearson_R_vs_pixel_size.ipynb` | `pearson_r_vs_pixel_size.csv` | `pearsonR_vs_pixelsize_line_graph.m` | `pearsonR_pixel_size.svg` |
| ConvNeXt vs. plain U-Net generator | `6_compare_conv_to_unet_pix2pix.ipynb` | `pearsonr_comparison_convnext_unet_skin_samples.csv` | `Supp_pearsonR_Conv_vs_Unet.m` | `conv_vs_unet_pearsonR.svg` |
| vs. HEX baseline (patch and pixel) | `7_compare_DONNIE_to_HEX_{patch,pixel}.ipynb` | `pearsonr_comparison_DONNIE_HEX_{patch,pixel}_skin_samples.csv` | `pearsonR_pixel_DONNIE_HEX.m` | `DONNIE_vs_HEX_pearsonR_{patch,pixel}.svg` |
| Positive-cell counts per core | `8_final_pearsonR_plots.ipynb` | `skin_scatter_data_3_23_26.csv` | `supplemental_counts_per_core_R.m` | `sox10_counts_scatterplot.svg`, `cd3e_counts_scatterplot.svg` |
| Ki67 / mitotic figures | `mitotic_figure_Ki67.ipynb` | `ki67_nuclear_{GT_vs_pred,thresholds}.csv` | `ki67_plots.m` | `ki67_nuclear_scatterplot.svg` |

Each MATLAB script sets its CSV folder at the top. To regenerate an SVG, uncomment its `saveas(...)` line;
`islet_barplot.m` and `pearsonR_CODEX.m` have one per output, so uncomment the one you want.

---

## Notebook index

**Env** column: `main` = `pix2pix_convnext`, `stardist` = `stardist_gpu`.

### `data/`: dataset construction

| Notebook | Env | Purpose |
|---|---|---|
| [`0_align_IF_to_HE.ipynb`](data/0_align_IF_to_HE.ipynb) | main | Affine registration of CODEX to H&E; per-channel uint8 rescaling |
| [`1_make_training_tiles.ipynb`](data/1_make_training_tiles.ipynb) | main | Tissue mask, train/val/test regions, elastic registration, IoU filtering, paired tile export |
| [`2_make_training_splits.ipynb`](data/2_make_training_splits.ipynb) | main | 80/20 train/val split CSVs |

### `eval/pancreas_destain/`: Experiment 1

| Notebook | Env | Purpose |
|---|---|---|
| [`islet_ROI_pearsonR.ipynb`](eval/pancreas_destain/islet_ROI_pearsonR.ipynb) | main | **Main result.** Pearson r, SSIM and RMSE over 12 islet ROIs, direct vs. postHE |
| [`dapi_segmentation_islet_ROIs.ipynb`](eval/pancreas_destain/dapi_segmentation_islet_ROIs.ipynb) | stardist | StarDist nuclei from ground-truth DAPI in each islet ROI; QuPath geojson |
| [`test_ROI_celltyping.ipynb`](eval/pancreas_destain/test_ROI_celltyping.ipynb) | main | Per-cell CPA/GCG/INS positivity in the islet ROIs, both models vs. ground truth |
| [`fig2_find_tiles_for_figure.ipynb`](eval/pancreas_destain/fig2_find_tiles_for_figure.ipynb) | main | Browse sec52/sec53 tiles to pick figure examples |

### `eval/CODEX/`: Experiment 2

| Notebook / script | Env | Purpose |
|---|---|---|
| [`02_train_test_patient_overlap.ipynb`](eval/CODEX/02_train_test_patient_overlap.ipynb) | main | Patients shared between the training TMAs (1665, 1666) and the test TMA (1667) |
| [`make_HE_testing_tiles.ipynb`](eval/CODEX/make_HE_testing_tiles.ipynb) | main | Registered 256 px test tiles from TMA_1667, with per-tile IoU |
| [`predict_on_TMAs.sh`](eval/CODEX/predict_on_TMAs.sh) | main | Per-core inference with `wsi_inference.py` |
| [`0_predict_on_tiles.ipynb`](eval/CODEX/0_predict_on_tiles.ipynb) | main | Tile-level prediction |
| [`1_make_nuclei_cyto_masks.ipynb`](eval/CODEX/1_make_nuclei_cyto_masks.ipynb) | stardist | Tile-level StarDist (`2D_versatile_fluo`) on ground-truth DAPI; 5 px cytoplasmic ring |
| [`00_build_cells_dfs.ipynb`](eval/CODEX/00_build_cells_dfs.ipynb) | stardist | **Per-core pipeline for the figures.** StarDist `2D_versatile_he` on H&E; per-cell tables; per-marker Pearson r and F1; PCA/UMAP |
| [`5_find_TMAs_to_plot.ipynb`](eval/CODEX/5_find_TMAs_to_plot.ipynb) | main | Pick representative cores for figures |
| [`6_compare_conv_to_unet_pix2pix.ipynb`](eval/CODEX/6_compare_conv_to_unet_pix2pix.ipynb) | main | ConvNeXt vs. plain U-Net generator |
| [`7_compare_DONNIE_to_HEX_patch.ipynb`](eval/CODEX/7_compare_DONNIE_to_HEX_patch.ipynb) | main | vs. HEX baseline, patch level |
| [`7_compare_DONNIE_to_HEX_pixel.ipynb`](eval/CODEX/7_compare_DONNIE_to_HEX_pixel.ipynb) | main | vs. HEX baseline, pixel level |
| [`8_final_pearsonR_plots.ipynb`](eval/CODEX/8_final_pearsonR_plots.ipynb) | main | **Pixel- and cell-level Pearson r**; lymphocyte detection; figure CSVs |
| [`9_1pearson_R_vs_pixel_size.ipynb`](eval/CODEX/9_1pearson_R_vs_pixel_size.ipynb) | main | Pearson r as a function of patch/pixel size |
| [`9_UMAP_clustering_heatmaps.ipynb`](eval/CODEX/9_UMAP_clustering_heatmaps.ipynb) | main | **Clustering.** Cluster ground truth, apply the same embedding to predictions; proportions and heatmaps |
| [`figure3_f1_scores.ipynb`](eval/CODEX/figure3_f1_scores.ipynb) | main | F1 by cell-type subset |
| [`mitotic_figure_Ki67.ipynb`](eval/CODEX/mitotic_figure_Ki67.ipynb) | stardist | Ki67 / mitotic figure analysis (supplementary) |
| [`test_DONNIE_vs_deeplabv3.ipynb`](eval/CODEX/test_DONNIE_vs_deeplabv3.ipynb) | main | vs. DeepLabV3 and UNetRegressW baselines (supplementary) |
| [`supp_CD3e_model_vs_allCD3e.ipynb`](eval/CODEX/supp_CD3e_model_vs_allCD3e.ipynb) | stardist | Single-channel model vs. the 30-channel model; not part of the paper. The model labelled "CD3e" here was trained on channel 18, which is CD8 |
| [`metadata_training.ipynb`](eval/CODEX/metadata_training.ipynb) | main | TMA core ↔ clinical table mapping; training tiles per core |
| [`TMAs_make_ome_tif_HE_IF.ipynb`](eval/CODEX/TMAs_make_ome_tif_HE_IF.ipynb) | main | Pack H&E + IF into OME-TIFF for QuPath |
| [`functions.py`](eval/CODEX/functions.py) | — | `dilate_nuclei`, `mean_intensity_masks`, `get_mean_intensity_per_object`, `update_accumulators` |
| [`masked_channel_experiment/`](eval/CODEX/masked_channel_experiment/) | main | Evaluation and plots for [masked-channel training](#masked-channel-training) |

### `eval/TCGA_SKCM/`: TCGA-SKCM

Numbered scripts `01`–`08` and notebooks `09`, `10` and `check_cluster_identities.ipynb`; see
[its README](eval/TCGA_SKCM/README.md).

### `eval/` (top level): visualization utilities

| Notebook | Env | Purpose |
|---|---|---|
| [`make_gt_pred_RGB_images.ipynb`](eval/make_gt_pred_RGB_images.ipynb) | main | Histogram-match prediction to ground truth and render RGB composites |
| [`make_ome_tif_HE_IF.ipynb`](eval/make_ome_tif_HE_IF.ipynb) | main | Pack H&E + IF into a pyramidal OME-TIFF for QuPath |
| [`make_ome_tif_from_tif.ipynb`](eval/make_ome_tif_from_tif.ipynb) | main | Convert a plain multi-channel TIFF to pyramidal OME-TIFF |

---

## Reproducibility notes

**Intensity scaling.** Raw IF and CODEX images are converted to uint8 with per-channel `[low, high]`
ranges chosen by eye to match across slides without saturating: `c_dict_1665`, `c_dict_1666` and `c_dict`
in `0_align_IF_to_HE.ipynb`, and `ranges` in `islet_ROI_pearsonR.ipynb`. Reuse these values to reproduce
the same intensities.

**Pancreas channel order.** `islet_ROI_pearsonR.ipynb` applies `np.roll(im_GT, shift=-1, axis=2)` to the
`SNP032_55` ground truth to correct a channel-order error at acquisition. This is required for the labels
`[DAPI, CPA, GCG, INS]` to be correct.

**Random seeds.** Data construction and embeddings are seeded (`np.random.seed(67)` / `random.seed(67)` for
tile sampling and splits, `random_state=42` for UMAP and clustering). Training is not seeded, so retraining
will not reproduce the paper's weights exactly.

---

## License and citation

**License:** the code and model weights are released under the
[Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License](https://creativecommons.org/licenses/by-nc-nd/4.0/)
(CC BY-NC-ND 4.0); see [`LICENSE`](LICENSE). They may be used for non-commercial research with
attribution. Commercial use and redistribution of modified versions are not permitted without permission
from the authors.

**Citation:** to be added on publication.
