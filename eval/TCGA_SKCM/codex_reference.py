"""CODEX ground-truth skin cells and their cluster labels: the reference for cell typing."""

import numpy as np
import pandas as pd

import tcga_config as cfg


def load_reference():
    """(22-marker matrix, cluster labels) for the CODEX ground-truth skin cells, row-aligned."""
    tma = pd.read_excel(cfg.CODEX_TMA_MAP, sheet_name='Full_TMAJ_Map')
    # TMA grid position -> per-core file name
    row_letter = {str(i): 'KJIHGFEDCBA'[i - 1] for i in range(1, 12)}
    col_num = {str(i): str(16 - i) for i in range(1, 16)}
    tma['file_name'] = [f'TMA_{r.ArrayBlockID}_{row_letter[str(r.Y)]}-{col_num[str(r.X)]}'
                        for r in tma.itertuples()]
    tissue = dict(zip(tma.file_name, tma.TissueTypeID))

    gt = pd.read_csv(cfg.CODEX_GT_CSV)
    gt = gt[gt.filename.map(lambda f: tissue.get(f, 'Unknown')) == 'Skin'].reset_index(drop=True)
    labels = pd.read_csv(cfg.CODEX_CLUSTERS_CSV)['Cluster'].astype(str).to_numpy()
    assert len(gt) == len(labels), f'{len(gt)} skin cells but {len(labels)} cluster labels'
    return gt[cfg.MARKERS].to_numpy(np.float32), labels
