"""Per-slide cell-type counts and cancer-to-CD8 proximity.

Populations, checked against the CODEX ground truth before anything is counted:
  cancer cells   clusters 0, 4, 7, 10, 13 (the five clusters with the highest SOX10 positivity)
  CD8 T cells    cluster 2 (the only cluster led by CD8; > 90% CD8+, > 50% CD3e+)
Positivity here is mean + 0.5 SD of that marker across all reference cells.

Proximity: one nearest-neighbour query (k-d tree on cell centroids) from every cancer cell to the
closest CD8 T cell. Distances are converted to microns with the slide's own pixel size from the
OME-TIFF header. pct_cancer_within_50um is the percentage of cancer cells with a CD8 T cell within
50 um; it is NaN for a slide with no CD8 T cells.

Output: slide_features.csv, one row per slide with
  slide, mpp_um, n_cells, n_cluster_0..n_cluster_14, n_cd8, pct_cd8, n_cancer, pct_cancer,
  pct_cancer_within_50um

Usage:
    python 08_slide_features.py
"""

import re

import numpy as np
import pandas as pd
import tifffile
from scipy.spatial import cKDTree
from tqdm.auto import tqdm

import tcga_config as cfg
from codex_reference import load_reference

CLUSTERS = [str(i) for i in range(cfg.N_CLUSTERS)]


def check_cluster_identities():
    """Raise if the CD8 and cancer cluster calls do not hold in the CODEX ground truth."""
    X, labels = load_reference()
    gt = pd.DataFrame(X, columns=cfg.MARKERS).assign(Cluster=labels)
    means = gt.groupby('Cluster')[cfg.MARKERS].mean().loc[CLUSTERS]
    zscore = (means - means.mean()) / means.std()
    positive = gt[cfg.MARKERS] > (gt[cfg.MARKERS].mean() + 0.5 * gt[cfg.MARKERS].std())
    pct_pos = positive.groupby(gt.Cluster).mean().loc[CLUSTERS] * 100

    cd8_led = [c for c in CLUSTERS if zscore.loc[c].idxmax() == 'CD8_cyto']
    assert cd8_led == [cfg.CD8_CLUSTER], f'clusters led by CD8: {cd8_led}'
    assert pct_pos.loc[cfg.CD8_CLUSTER, 'CD8_cyto'] > 90
    assert pct_pos.loc[cfg.CD8_CLUSTER, 'CD3e_cyto'] > 50
    top5_sox10 = set(pct_pos['SOX10_nuclear'].nlargest(5).index)
    assert top5_sox10 == set(cfg.CANCER_CLUSTERS), f'top-5 SOX10+ clusters: {sorted(top5_sox10)}'
    print(f"cluster {cfg.CD8_CLUSTER}: {pct_pos.loc[cfg.CD8_CLUSTER, 'CD8_cyto']:.1f}% CD8+, "
          f"{pct_pos.loc[cfg.CD8_CLUSTER, 'CD3e_cyto']:.1f}% CD3e+; "
          f"cancer clusters {cfg.CANCER_CLUSTERS} = top-5 SOX10+")


def slide_mpp(stem):
    """Level-0 microns per pixel from the OME-XML header (no pixel data read)."""
    with tifffile.TiffFile(cfg.PRED_DIR / f'{stem}.ome.tiff') as tf:
        m = re.search(r'PhysicalSizeX="([^"]+)"', tf.ome_metadata or '')
    if m is None:
        raise ValueError(f'{stem}: no PhysicalSizeX in the OME-XML')
    return float(m.group(1))


def slide_features(stem):
    mpp = slide_mpp(stem)
    xy = pd.read_parquet(cfg.CELL_DIR / f'{stem}.parquet', columns=['cellID', 'centroid_x', 'centroid_y'])
    lab = pd.read_parquet(cfg.CLUSTER_DIR / f'{stem}.parquet', columns=['cellID', 'Cluster'])
    df = xy.merge(lab, on='cellID', how='inner', validate='one_to_one')

    cluster = df.Cluster.astype(str).to_numpy()
    xy_px = df[['centroid_x', 'centroid_y']].to_numpy(np.float64)
    n = len(df)
    counts = pd.Series(cluster).value_counts().reindex(CLUSTERS, fill_value=0)

    cd8_xy = xy_px[cluster == cfg.CD8_CLUSTER]
    cancer_xy = xy_px[np.isin(cluster, cfg.CANCER_CLUSTERS)]
    if len(cd8_xy) and len(cancer_xy):
        d_um = cKDTree(cd8_xy).query(cancer_xy, k=1, workers=-1)[0] * mpp
        within = 100 * float((d_um <= cfg.RADIUS_UM).mean())
    else:
        within = np.nan

    return {
        'slide': stem, 'mpp_um': mpp, 'n_cells': n,
        **{f'n_cluster_{c}': int(counts[c]) for c in CLUSTERS},
        'n_cd8': len(cd8_xy), 'pct_cd8': 100 * len(cd8_xy) / n,
        'n_cancer': len(cancer_xy), 'pct_cancer': 100 * len(cancer_xy) / n,
        f'pct_cancer_within_{cfg.RADIUS_UM}um': within,
    }


def main():
    if cfg.SLIDE_FEATURES.exists():
        raise FileExistsError(f'{cfg.SLIDE_FEATURES} already exists; move it aside to recompute')
    check_cluster_identities()
    stems = sorted(p.stem for p in cfg.CLUSTER_DIR.glob('*.parquet'))
    rows = [slide_features(s) for s in tqdm(stems, desc='slides', unit='slide')]
    pd.DataFrame(rows).to_csv(cfg.SLIDE_FEATURES, index=False)
    print(f'{len(rows)} slides -> {cfg.SLIDE_FEATURES}')


if __name__ == '__main__':
    main()
