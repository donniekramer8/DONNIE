"""Segment nuclei on the predicted DAPI channel of every DONNIE OME-TIFF with StarDist.

Model: pretrained StarDist2D '2D_versatile_fluo'. For each slide, DAPI intensities are scaled
between their 1st and 99.8th percentiles, estimated on a downsampled pyramid level (level 4).
Whole slides are segmented at full resolution in 4096 px blocks with 128 px overlap and context.

Output, one file per slide: <slide>.geojson, a JSON array of polygon features (QuPath-readable):
  geometry.coordinates[0]   closed ring of [x, y] vertices (level-0 px, 2 decimals)
  properties.centroid       [y, x] of the nucleus centre
The position of a feature in the array is the cell's id (cellID) in every later table.

Usage (stardist environment):
    python 05_segment_nuclei.py [--pred-dir DIR] [--seg-dir DIR] [--reverse]
Slides whose .geojson already exists are skipped, so two machines can share one output folder:
run one forwards and one with --reverse and they meet in the middle.
"""

import argparse
import json
import os
import socket
from pathlib import Path

import numpy as np
import tifffile
from csbdeep.data import Normalizer, normalize_mi_ma
from stardist.models import StarDist2D

import tcga_config as cfg

DAPI_CHANNEL = cfg.OME_CHANNELS.index('DAPI')
PMIN, PMAX = 1.0, 99.8
PERCENTILE_LEVEL = 4


class RangeNormalizer(Normalizer):
    """Scale intensities from [mi, ma] to [0, 1]."""

    def __init__(self, mi, ma):
        self.mi, self.ma = mi, ma

    def before(self, x, axes):
        return normalize_mi_ma(x, self.mi, self.ma, dtype=np.float32)

    def after(*args, **kwargs):
        raise NotImplementedError

    @property
    def do_after(self):
        return False


def read_dapi(path, level=0):
    with tifffile.TiffFile(path) as tf:
        levels = tf.series[0].levels
        return levels[min(level, len(levels) - 1)].asarray(key=DAPI_CHANNEL)


def write_geojson(details, out_file):
    """Write StarDist polygons as a JSON array of QuPath cell features."""
    coords = np.asarray(details['coord'])     # (n, 2, n_rays), rows are (y, x)
    rings = coords[:, ::-1, :].transpose(0, 2, 1)                    # (n, n_rays, [x, y])
    rings = np.concatenate([rings, rings[:, :1, :]], axis=1)         # close each ring
    rings = np.round(rings.astype(np.float64), 2).tolist()
    centroids = np.asarray(details['points']).astype(int).tolist()   # [y, x]
    features = [{'type': 'Feature', 'id': 'PathCellObject',
                 'geometry': {'type': 'Polygon', 'coordinates': [ring]},
                 'properties': {'objectType': 'cell',
                                'classification': {'name': 'Nuclei', 'color': [97, 214, 59]},
                                'centroid': centroid}}
                for ring, centroid in zip(rings, centroids)]
    # never leave a truncated file; host+pid in the name so two machines meeting on one slide don't collide
    partial = out_file.with_name(f'{out_file.name}.{socket.gethostname()}.{os.getpid()}.partial')
    partial.write_text(json.dumps(features))
    os.replace(partial, out_file)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--pred-dir', type=Path, default=cfg.PRED_DIR, help='folder of <slide>.ome.tiff')
    parser.add_argument('--seg-dir', type=Path, default=cfg.SEG_DIR, help='output folder for <slide>.geojson')
    parser.add_argument('--reverse', action='store_true', help='process slides last to first')
    args = parser.parse_args()

    args.seg_dir.mkdir(parents=True, exist_ok=True)
    model = StarDist2D.from_pretrained('2D_versatile_fluo')

    slides = sorted(args.pred_dir.glob('*.ome.tiff'), reverse=args.reverse)
    print(f'{len(slides)} predicted slides')
    for k, path in enumerate(slides, 1):
        stem = path.name[:-len('.ome.tiff')]
        out = args.seg_dir / f'{stem}.geojson'
        if out.exists():
            print(f'[{k}/{len(slides)}] {stem}: already segmented, skipping', flush=True)
            continue
        print(f'[{k}/{len(slides)}] {stem}: segmenting...', flush=True)
        small = read_dapi(path, PERCENTILE_LEVEL)
        mi, ma = float(np.percentile(small, PMIN)), float(np.percentile(small, PMAX))
        dapi = read_dapi(path)
        normalizer = RangeNormalizer(mi, max(ma, mi + 1.0))
        try:
            _, details = model.predict_instances_big(
                dapi, axes='YX', block_size=4096, min_overlap=128, context=128,
                normalizer=normalizer, n_tiles=(4, 4))
        except RuntimeError as e:
            # an object wider than the block overlap (usually an artifact) can't be stitched;
            # redo only this slide with a wider overlap so every other slide keeps the defaults
            if 'min_overlap' not in str(e):
                raise
            print(f'[{k}/{len(slides)}] {stem}: {e} Retrying with min_overlap=context=384', flush=True)
            _, details = model.predict_instances_big(
                dapi, axes='YX', block_size=4096, min_overlap=384, context=384,
                normalizer=normalizer, n_tiles=(4, 4))
        write_geojson(details, out)
        print(f'[{k}/{len(slides)}] {stem}: {len(details["points"]):,} nuclei', flush=True)


if __name__ == '__main__':
    main()
