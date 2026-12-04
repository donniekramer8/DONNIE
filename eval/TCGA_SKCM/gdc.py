"""Small GDC API helpers for TCGA-SKCM."""

import io
import json
import urllib.request

import numpy as np
import pandas as pd

GDC_API = 'https://api.gdc.cancer.gov'
PROJECT = 'TCGA-SKCM'

# BCR Biotab tables: file name, and which of the three header rows holds usable column names
BIOTAB_FILES = {
    'patient': ('nationwidechildrens.org_clinical_patient_skcm.txt', 1),
    'follow_up': ('nationwidechildrens.org_clinical_follow_up_v2.0_skcm.txt', 1),
    'diagnostic_slides': ('nationwidechildrens.org_biospecimen_diagnostic_slides_skcm.txt', 0),
}
MISSING = ['[Not Available]', '[Not Applicable]', '[Unknown]', '[Not Evaluated]',
           '[Discrepancy]', '[Completed]']


def gdc_query(endpoint, filters, fields, size=10000):
    """POST a query to a GDC endpoint and return the list of hits."""
    body = {'filters': filters, 'fields': ','.join(fields), 'format': 'JSON', 'size': str(size)}
    request = urllib.request.Request(f'{GDC_API}/{endpoint}', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(request))['data']['hits']


def skcm_filter(*conditions):
    """AND of the project filter and any extra {field: values} conditions."""
    content = [{'op': 'in', 'content': {'field': 'cases.project.project_id', 'value': [PROJECT]}}]
    for field, values in conditions:
        content.append({'op': 'in', 'content': {'field': field, 'value': list(values)}})
    return {'op': 'and', 'content': content}


def get_biotab(name):
    """Download one BCR Biotab table as a DataFrame. Its first three lines are headers: two sets
    of column names (the second is blank in some tables) and CDE ids."""
    file_name, header_row = BIOTAB_FILES[name]
    hits = gdc_query('files', skcm_filter(('file_name', [file_name])), ['file_id'])
    raw = urllib.request.urlopen(f"{GDC_API}/data/{hits[0]['file_id']}").read().decode()
    other_headers = [r for r in (0, 1, 2) if r != header_row]
    return pd.read_csv(io.StringIO(raw), sep='\t', header=0, skiprows=other_headers,
                       na_values=MISSING)


def get_survival(patient, follow_up):
    """Overall survival per patient from the latest record across baseline and follow-ups."""
    cols = ['bcr_patient_barcode', 'vital_status', 'days_to_death', 'days_to_last_followup']
    records = pd.concat([patient[cols], follow_up[cols]])
    for c in ['days_to_death', 'days_to_last_followup']:
        records[c] = pd.to_numeric(records[c], errors='coerce')

    per_patient = records.groupby('bcr_patient_barcode').agg(
        dead=('vital_status', lambda s: (s == 'Dead').any()),
        days_to_death=('days_to_death', 'max'),
        last_followup=('days_to_last_followup', 'max'),
    )
    per_patient['os_days'] = np.where(per_patient.dead, per_patient.days_to_death,
                                      per_patient.last_followup)
    return per_patient[['os_days', 'dead']].reset_index().rename(
        columns={'bcr_patient_barcode': 'tcga_barcode'})


def get_demographics():
    """Age at index and sex at birth per patient, from the GDC cases endpoint."""
    hits = gdc_query('cases', {'op': 'in', 'content': {'field': 'project.project_id',
                                                       'value': [PROJECT]}},
                     ['submitter_id', 'demographic.age_at_index', 'demographic.sex_at_birth'])
    return pd.DataFrame([{
        'tcga_barcode': h['submitter_id'],
        'age': (h.get('demographic') or {}).get('age_at_index'),
        'sex': (h.get('demographic') or {}).get('sex_at_birth'),
    } for h in hits])
