"""Paths for the TCGA-SKCM pipeline. Edit the three settings below; everything else derives from them."""

from pathlib import Path

# ---- edit these -------------------------------------------------------------------------------
TCGA_ROOT = Path('<TCGA_ROOT>')     # all TCGA inputs/outputs
CODEX_ROOT = Path('<CODEX_ROOT>')   # the CODEX dataset
# Cluster labels of the CODEX ground-truth skin cells, one row per cell in the same order as the
# skin subset of df_GT_combined.csv (written by eval/CODEX/9_UMAP_clustering_heatmaps.ipynb).
CODEX_CLUSTERS_CSV = Path('<FIGURES_DIR>/codex_figure4/umap_df_GT.csv')
# -----------------------------------------------------------------------------------------------

REPO = Path(__file__).resolve().parents[2]
SRC_DIR = REPO / 'src'
CODEX_EVAL_DIR = REPO / 'eval' / 'CODEX'

# GDC downloads
SLIDE_DIR = TCGA_ROOT / 'slides_svs'                 # one folder per GDC file id, as gdc-client writes
RNASEQ_DIR = TCGA_ROOT / 'rnaseq_star_counts'
SLIDE_MANIFEST = TCGA_ROOT / 'gdc_manifest_dx_slides.txt'
RNASEQ_MANIFEST = TCGA_ROOT / 'gdc_manifest_rnaseq.txt'
RNASEQ_INDEX = TCGA_ROOT / 'rnaseq_index.csv'

# metadata and bulk RNA
SLIDE_TABLE = TCGA_ROOT / 'tcga_skcm_dx_slides.csv'      # written by 02
TPM_MIXTURE = TCGA_ROOT / 'tpm_mixture.txt'              # written by 03; upload to CIBERSORTx
RNASEQ_SAMPLE_MAP = TCGA_ROOT / 'rnaseq_sample_map.csv'  # written by 03
CIBERSORT_RESULT = TCGA_ROOT / 'CIBERSORTx_Adjusted.txt' # downloaded from CIBERSORTx

# DONNIE outputs
PRED_DIR = TCGA_ROOT / 'donnie_predictions'              # <slide>.ome.tiff
INFERENCE_LOG = PRED_DIR / 'inference_skipped.csv'
SEG_DIR = PRED_DIR / 'stardist_segmentation'             # <slide>.geojson
CELL_DIR = TCGA_ROOT / 'cellular_data'                   # <slide>.parquet: cellID, centroid, 22 markers
CLUSTER_DIR = TCGA_ROOT / 'cluster_assignments'          # <slide>.parquet: cellID, Cluster
SLIDE_FEATURES = TCGA_ROOT / 'slide_features.csv'
FIG_DIR = TCGA_ROOT / 'figures'                          # SVGs from notebooks 09 and 10

# CODEX ground-truth reference for cluster transfer
CODEX_GT_CSV = (CODEX_ROOT / 'testing_data' / 'TMA_1667_individual_cores_aligned'
                / 'csv_cellular_data' / 'df_GT_combined.csv')
CODEX_TMA_MAP = CODEX_ROOT / 'TMA info' / 'Recent_Melanoma_3_Clinical_Table_08.29.2024.xlsx'

# The 22 predicted markers, in the column order used by the CODEX reference
MARKERS = [
    'DAPI_nuclear', 'SOX10_nuclear', 'CD3e_cyto', 'CD4_cyto', 'CD20_cyto', 'HLA-A_cyto',
    'Collagen IV_cyto', 'PD-1_cyto', 'CD11c_cyto', 'EpCAM_cyto', 'SMA_cyto', 'Ki67_nuclear',
    'CD15_cyto', 'IFNG_cyto', 'CD141_cyto', 'CD8_cyto', 'CD14_cyto', 'Pan-Cytokeratin_cyto',
    'CD68_cyto', 'CD31_cyto', 'FOXP3_nuclear', 'Granzyme B_cyto',
]

# Channel order in the predicted OME-TIFF (config.CHANNELS_TO_PREDICT applied to the 30-marker panel)
OME_CHANNELS = [
    'DAPI', 'Ki67', 'CD20', 'FOXP3', 'IFNG', 'HLA-A', 'PD-1', 'Granzyme B', 'EpCAM', 'CD4', 'CD15',
    'CD11c', 'CD31', 'CD3e', 'CD8', 'SMA', 'CD14', 'Pan-Cytokeratin', 'CD141', 'CD68', 'SOX10',
    'Collagen IV',
]
NUCLEAR_MARKERS = {'DAPI', 'Ki67', 'FOXP3', 'SOX10'}

# Cluster identities (verified against the CODEX ground truth in 08_slide_features.py)
CANCER_CLUSTERS = ['0', '4', '7', '10', '13']
CD8_CLUSTER = '2'
N_CLUSTERS = 15
RADIUS_UM = 50
