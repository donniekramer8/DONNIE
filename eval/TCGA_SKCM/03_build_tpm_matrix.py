"""Build the CIBERSORTx mixture file from the downloaded STAR-Counts files.

  - one tumour sample per patient (the first aliquot by barcode, for the few patients with two)
  - linear-space TPM (tpm_unstranded), which CIBERSORTx expects for RNA-seq
  - STAR's four N_* QC rows removed; duplicate gene symbols collapsed to the row with the highest
    mean expression; genes that are zero in every sample removed

Writes tpm_mixture.txt (genes x patients, tab-separated, first column "Gene") and
rnaseq_sample_map.csv (the sample used for each patient).

CIBERSORTx (https://cibersortx.stanford.edu), "Impute Cell Fractions":
  signature matrix LM22, absolute mode, B-mode batch correction, 100 permutations,
  quantile normalisation disabled. Save the *_Adjusted.txt result as tcga_config.CIBERSORT_RESULT.

Usage:
    python 03_build_tpm_matrix.py
"""

import pandas as pd

import tcga_config as cfg

QC_ROWS = {'N_unmapped', 'N_multimapping', 'N_noFeature', 'N_ambiguous'}


def read_star_tsv(path):
    """TPM per gene symbol from one augmented_star_gene_counts.tsv."""
    df = pd.read_csv(path, sep='\t', comment='#', usecols=['gene_id', 'gene_name', 'tpm_unstranded'])
    df = df[~df.gene_id.isin(QC_ROWS) & df.gene_name.notna()]
    df['tpm_unstranded'] = pd.to_numeric(df.tpm_unstranded, errors='coerce')
    return df.dropna(subset=['tpm_unstranded']).set_index('gene_name')['tpm_unstranded']


def main():
    idx = (pd.read_csv(cfg.RNASEQ_INDEX)
             .sort_values(['tcga_barcode', 'aliquot_barcode'])
             .drop_duplicates('tcga_barcode'))

    series, used = {}, []
    for row in idx.itertuples(index=False):
        tsv = sorted((cfg.RNASEQ_DIR / row.file_id).glob('*.tsv'))
        if not tsv:
            print(f'missing on disk: {row.file_id} ({row.tcga_barcode})')
            continue
        series[row.tcga_barcode] = read_star_tsv(tsv[0])
        used.append(row)
    mat = pd.DataFrame(series)

    order = mat.mean(axis=1).sort_values(ascending=False).index
    mat = mat.loc[order]
    mat = mat[~mat.index.duplicated(keep='first')]
    mat = mat[mat.sum(axis=1) > 0].sort_index()
    mat.index.name = 'Gene'

    mat.to_csv(cfg.TPM_MIXTURE, sep='\t', float_format='%.4f')
    pd.DataFrame(used).to_csv(cfg.RNASEQ_SAMPLE_MAP, index=False)
    print(f'{mat.shape[0]} genes x {mat.shape[1]} patients -> {cfg.TPM_MIXTURE}')


if __name__ == '__main__':
    main()
