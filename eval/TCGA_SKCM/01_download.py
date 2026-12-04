"""Download TCGA-SKCM diagnostic H&E slides and bulk RNA-seq from the GDC.

Builds a gdc-client manifest for each data type and downloads it:
  - every FFPE diagnostic (DX) slide image (open access), and
  - STAR-Counts gene expression for every primary and metastatic tumour sample.

Also writes rnaseq_index.csv (file id -> patient -> sample -> aliquot).

Requires gdc-client on PATH: https://gdc.cancer.gov/access-data/gdc-data-transfer-tool

Usage:
    python 01_download.py              # both
    python 01_download.py --slides
    python 01_download.py --rnaseq
"""

import argparse
import subprocess

import pandas as pd

import tcga_config as cfg
from gdc import gdc_query, skcm_filter

MANIFEST_COLUMNS = {'file_id': 'id', 'file_name': 'filename', 'md5sum': 'md5',
                    'file_size': 'size', 'state': 'state'}
FILE_FIELDS = list(MANIFEST_COLUMNS)


def dx_slide_files():
    hits = gdc_query('files', skcm_filter(('data_type', ['Slide Image'])),
                     FILE_FIELDS + ['cases.submitter_id'])
    df = pd.DataFrame([{**{f: h[f] for f in FILE_FIELDS},
                        'tcga_barcode': h['cases'][0]['submitter_id']} for h in hits])
    return df[df.file_name.str.contains('-DX')].sort_values('file_name').reset_index(drop=True)


def rnaseq_files():
    hits = gdc_query('files', skcm_filter(
        ('data_category', ['Transcriptome Profiling']),
        ('data_type', ['Gene Expression Quantification']),
        ('analysis.workflow_type', ['STAR - Counts']),
        ('access', ['open']),
    ), FILE_FIELDS + ['cases.submitter_id', 'cases.samples.sample_type',
                      'cases.samples.submitter_id',
                      'cases.samples.portions.analytes.aliquots.submitter_id'])
    rows = []
    for h in hits:
        case = h['cases'][0]
        sample = case['samples'][0]
        aliquots = [a['submitter_id'] for p in sample.get('portions', []) or []
                    for an in p.get('analytes', []) or [] for a in an.get('aliquots', []) or []]
        rows.append({**{f: h[f] for f in FILE_FIELDS},
                     'tcga_barcode': case['submitter_id'],
                     'sample_barcode': sample['submitter_id'],
                     'aliquot_barcode': aliquots[0] if aliquots else '',
                     'sample_type': sample['sample_type']})
    df = pd.DataFrame(rows)
    tumour = df.sample_type.str.contains('Primary|Metastatic', case=False, na=False)
    return df[tumour].sort_values(['tcga_barcode', 'aliquot_barcode']).reset_index(drop=True)


def download(files, manifest, out_dir):
    files[FILE_FIELDS].rename(columns=MANIFEST_COLUMNS).to_csv(manifest, sep='\t', index=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'{len(files)} files ({files.file_size.sum() / 1e9:.1f} GB) -> {out_dir}')
    subprocess.run(['gdc-client', 'download', '-m', str(manifest), '-d', str(out_dir),
                    '-n', '8', '--retry-amount', '5', '--wait-time', '30'], check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--slides', action='store_true')
    parser.add_argument('--rnaseq', action='store_true')
    args = parser.parse_args()
    both = not (args.slides or args.rnaseq)
    cfg.TCGA_ROOT.mkdir(parents=True, exist_ok=True)

    if args.slides or both:
        slides = dx_slide_files()
        print(f'DX slides: {len(slides)} files, {slides.tcga_barcode.nunique()} patients')
        download(slides, cfg.SLIDE_MANIFEST, cfg.SLIDE_DIR)

    if args.rnaseq or both:
        rna = rnaseq_files()
        print(f'RNA-seq tumour samples: {len(rna)} files, {rna.tcga_barcode.nunique()} patients')
        rna.to_csv(cfg.RNASEQ_INDEX, index=False)
        download(rna, cfg.RNASEQ_MANIFEST, cfg.RNASEQ_DIR)


if __name__ == '__main__':
    main()
