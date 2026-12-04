"""One row per TCGA-SKCM diagnostic (DX) slide, with the sample it was cut from and the clinical
data needed for survival. Everything is downloaded fresh from the GDC.

Slide type (primary / metastatic) is taken from the biospecimen diagnostic_slides table, which
records the TCGA sample each FFPE slide was cut from. The sample code written into the slide's file
name (-01Z / -06Z) is kept for reference but is not used: it often disagrees with that table.

Columns:
  slide_id, tcga_barcode, slide_file, gdc_file_id
  filename_sample_code     sample code in the file name (reference only)
  table_sample             TCGA sample the slide was cut from (diagnostic_slides)
  slide_type               primary / metastatic, from table_sample
  submitted_tumor_type     type of the tumour submitted to TCGA (patient table)
  stage                    AJCC pathologic stage
  dts_days                 days from initial diagnosis to the submitted tumour
  os_days, dead            overall survival from diagnosis (latest of baseline and follow-ups)
  obs_days                 OS - DTS: survival from the date the submitted tumour was collected
  age, sex

Usage:
    python 02_build_slide_table.py
"""

import numpy as np
import pandas as pd

import tcga_config as cfg
from gdc import get_biotab, get_demographics, get_survival, gdc_query, skcm_filter


def main():
    if cfg.SLIDE_TABLE.exists():
        raise FileExistsError(f'{cfg.SLIDE_TABLE} already exists; move it aside to rebuild')
    hits = gdc_query('files', skcm_filter(('data_type', ['Slide Image'])),
                     ['file_name', 'file_id', 'cases.submitter_id'])
    slides = pd.DataFrame([{'slide_file': h['file_name'], 'gdc_file_id': h['file_id'],
                            'tcga_barcode': h['cases'][0]['submitter_id']} for h in hits])

    # e.g. TCGA-EE-A2M6-01Z-00-DX1.78D26DB4-610E-46E8-87C6-192A1E4741BC.svs
    slides['slide_id'] = slides.slide_file.str.split('.').str[0]
    slides['slide_uuid'] = slides.slide_file.str.split('.').str[1]
    dx = slides[slides.slide_id.str.split('-').str[-1].str.startswith('DX')].copy()
    dx['filename_sample_code'] = dx.slide_id.str.split('-').str[3].str[:2]

    # sample each slide was cut from, joined on the slide UUID in the file name
    diag = get_biotab('diagnostic_slides')[['ffpe_slide_uuid', 'bcr_sample_barcode']]
    dx = dx.merge(diag, left_on='slide_uuid', right_on='ffpe_slide_uuid', how='left')
    dx = dx.rename(columns={'bcr_sample_barcode': 'table_sample'})

    # sample code 01 = primary tumour; 06 / 07 = metastasis. The one slide absent from the
    # table keeps the type from its file name.
    code = dx.table_sample.str[13:15].fillna(dx.filename_sample_code)
    dx['slide_type'] = np.where(code == '01', 'primary', 'metastatic')

    patient = get_biotab('patient')
    clinical = patient[['bcr_patient_barcode', 'pathologic_stage', 'submitted_tumor_location',
                        'days_to_submitted_specimen_dx']].rename(columns={
        'bcr_patient_barcode': 'tcga_barcode',
        'pathologic_stage': 'stage',
        'submitted_tumor_location': 'submitted_tumor_type',
        'days_to_submitted_specimen_dx': 'dts_days',
    })
    clinical['dts_days'] = pd.to_numeric(clinical.dts_days, errors='coerce')
    clinical = (clinical.merge(get_survival(patient, get_biotab('follow_up')), on='tcga_barcode',
                               how='left')
                        .merge(get_demographics(), on='tcga_barcode', how='left'))
    clinical['obs_days'] = clinical.os_days - clinical.dts_days

    table = dx.merge(clinical, on='tcga_barcode', how='left')[[
        'slide_id', 'tcga_barcode', 'filename_sample_code', 'table_sample', 'slide_type',
        'submitted_tumor_type', 'stage', 'dts_days', 'os_days', 'obs_days', 'dead',
        'age', 'sex', 'slide_file', 'gdc_file_id',
    ]].sort_values(['tcga_barcode', 'slide_id']).reset_index(drop=True)

    cfg.SLIDE_TABLE.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(cfg.SLIDE_TABLE, index=False)
    table.to_excel(cfg.SLIDE_TABLE.with_suffix('.xlsx'), index=False)

    print(f'{len(table)} DX slides, {table.tcga_barcode.nunique()} patients -> {cfg.SLIDE_TABLE}')
    print(f'{table.table_sample.notna().sum()} found in diagnostic_slides\n')
    print(pd.crosstab(table.filename_sample_code, table.table_sample.str[13:15].fillna('missing'),
                      rownames=['file name code'], colnames=['diagnostic_slides code']).to_string())


if __name__ == '__main__':
    main()
