"""Measure the mean predicted intensity of every marker in every segmented cell.

For each slide, the StarDist nuclei are rasterised tile by tile (2048 px, with a 32 px halo so
cells on tile edges are complete). Each nucleus is grown by a 5 px ring with watershed expansion,
so neighbouring rings do not overlap. Nuclear markers (DAPI, Ki67, FOXP3, SOX10) are averaged over
the nucleus, the other 18 over the ring. A cell is measured only in the tile that holds its
centroid, so no cell is counted twice. Cells with no pixels in a compartment get 0.

Output, one file per slide: <slide>.parquet with
  cellID (position of the nucleus in the GeoJSON), centroid_x, centroid_y (level-0 px), 22 markers

Usage:
    python 06_measure_cells.py [--pred-dir DIR] [--seg-dir DIR] [--cell-dir DIR] [--reverse]
Slides whose .parquet already exists are skipped, so two machines can share one output folder:
run one forwards and one with --reverse and they meet in the middle.
"""

import argparse
import json
import os
import socket
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import zarr
from skimage.draw import polygon as draw_polygon
from tqdm.auto import tqdm

import tcga_config as cfg

sys.path.insert(0, str(cfg.CODEX_EVAL_DIR))
from functions import dilate_nuclei  # noqa: E402  (same ring expansion as the CODEX evaluation)

EXPANSION_PIXELS = 5
TILE = 2048
PAD = 32

# OME channel index -> output column, e.g. 0 -> 'DAPI_nuclear', 14 -> 'CD8_cyto'
CHANNEL_COLS = [f"{m}_{'nuclear' if m in cfg.NUCLEAR_MARKERS else 'cyto'}" for m in cfg.OME_CHANNELS]
NUC_CH = [i for i, m in enumerate(cfg.OME_CHANNELS) if m in cfg.NUCLEAR_MARKERS]
CYTO_CH = [i for i, m in enumerate(cfg.OME_CHANNELS) if m not in cfg.NUCLEAR_MARKERS]
assert set(CHANNEL_COLS) == set(cfg.MARKERS)


def stream_geojson_features(path, chunk=1 << 23, compact_at=1 << 22):
    """Yield (index, feature) from a top-level JSON array without loading the whole file."""
    dec = json.JSONDecoder()
    idx = 0
    with open(path, 'r', encoding='utf-8') as fh:
        buf = fh.read(chunk)
        start = buf.find('[')
        if start < 0:
            raise ValueError(f'{path} does not start with a JSON array')
        pos = start + 1
        eof = False

        def refill():
            nonlocal buf, pos, eof
            buf = buf[pos:]
            pos = 0
            if not eof:
                more = fh.read(chunk)
                if more:
                    buf += more
                else:
                    eof = True

        while True:
            while pos < len(buf) and buf[pos] in ' \t\r\n,':
                pos += 1
            if pos >= len(buf):
                if eof:
                    return
                refill()
                continue
            if buf[pos] == ']':
                return
            try:
                obj, end = dec.raw_decode(buf, pos)
            except ValueError:
                if eof:
                    raise
                refill()
                continue
            pos = end
            yield idx, obj
            idx += 1
            if pos >= compact_at:
                refill()


def feature_to_cell(obj):
    """(centroid_y, centroid_x, polygon as int32 (N, 2) of [x, y]) from one GeoJSON feature."""
    cy, cx = obj['properties']['centroid']            # stored as [y, x]
    geom = obj['geometry']
    if geom['type'] == 'Polygon':
        ring = geom['coordinates'][0]
    elif geom['type'] == 'MultiPolygon':              # take the largest part
        ring = max((p[0] for p in geom['coordinates']), key=len)
    else:
        raise ValueError(f"unexpected geometry {geom['type']}")
    return int(cy), int(cx), np.rint(np.asarray(ring, dtype=np.float64)).astype(np.int32)


def load_slide_cells(geojson_pth, H, W, tile=TILE, pad=PAD):
    """Read one slide's nuclei into a compact polygon store and assign them to tiles.

    Returns a dict with
      cid, cx, cy   cellID (GeoJSON index) and centroid, level-0 px
      pts, off      polygon store: cell i is pts[off[i]:off[i + 1]]
      owner         {(row, col): idx}  cells whose centroid lies in that tile (measured there)
      touch         {(row, col): idx}  cells whose padded bbox reaches that tile (rasterised there)
    """
    cys, cxs, parts, npts, bb = [], [], [], [], []
    for _, obj in stream_geojson_features(geojson_pth):
        cy, cx, poly = feature_to_cell(obj)
        cys.append(cy)
        cxs.append(cx)
        parts.append(poly)
        npts.append(len(poly))
        bb.append(np.concatenate([poly.min(axis=0), poly.max(axis=0)]))   # x0, y0, x1, y1

    n = len(cys)
    if n == 0:
        raise ValueError(f'no features in {geojson_pth}')
    cy = np.asarray(cys, np.int32)
    cx = np.asarray(cxs, np.int32)
    pts = np.concatenate(parts)
    off = np.zeros(n + 1, np.int64)
    np.cumsum(np.asarray(npts, np.int64), out=off[1:])
    bb = np.asarray(bb, np.int32)
    del cys, cxs, parts, npts

    n_tr, n_tc = int(np.ceil(H / tile)), int(np.ceil(W / tile))
    otr = np.clip(cy // tile, 0, n_tr - 1).astype(np.int64)
    otc = np.clip(cx // tile, 0, n_tc - 1).astype(np.int64)

    key = otr * n_tc + otc
    order = np.argsort(key, kind='stable')
    skey = key[order]
    starts = np.flatnonzero(np.r_[True, skey[1:] != skey[:-1]])
    ends = np.r_[starts[1:], len(skey)]
    owner = {(int(k // n_tc), int(k % n_tc)): order[s:e] for k, s, e in zip(skey[starts], starts, ends)}

    # a cell near a tile edge is also rasterised in the neighbouring tiles its padded bbox reaches,
    # so the ring expansion there competes against it correctly
    tr0 = np.clip((bb[:, 1] - pad) // tile, 0, n_tr - 1)
    tr1 = np.clip((bb[:, 3] + pad) // tile, 0, n_tr - 1)
    tc0 = np.clip((bb[:, 0] - pad) // tile, 0, n_tc - 1)
    tc1 = np.clip((bb[:, 2] + pad) // tile, 0, n_tc - 1)
    spill = np.flatnonzero((tr0 != otr) | (tr1 != otr) | (tc0 != otc) | (tc1 != otc))
    extra = defaultdict(list)
    for i in spill:
        for tr in range(tr0[i], tr1[i] + 1):
            for tc in range(tc0[i], tc1[i] + 1):
                k = (tr, tc)
                if k != (otr[i], otc[i]) and k in owner:
                    extra[k].append(i)
    touch = {k: (np.concatenate([v, np.asarray(extra[k], np.int64)]) if k in extra else v)
             for k, v in owner.items()}

    return dict(cid=np.arange(n, dtype=np.int64), cx=cx, cy=cy, pts=pts, off=off,
                owner=owner, touch=touch, H=H, W=W)


def tile_window(key, H, W, tile=TILE, pad=PAD):
    """(core box, padded read box) for a tile, clipped to the image."""
    tr, tc = key
    y0, x0 = tr * tile, tc * tile
    y1, x1 = min(y0 + tile, H), min(x0 + tile, W)
    return (y0, y1, x0, x1), (max(0, y0 - pad), min(H, y1 + pad), max(0, x0 - pad), min(W, x1 + pad))


def measure_tile(z, key, cells):
    """Mean intensity per marker for the cells owned by one tile."""
    _, (ry0, ry1, rx0, rx1) = tile_window(key, cells['H'], cells['W'])
    th, tw = ry1 - ry0, rx1 - rx0
    touch_idx, own_idx = cells['touch'][key], cells['owner'][key]

    # nucleus label image: 0 = background, 1..n in touch_idx order
    lab = np.zeros((th, tw), np.int32)
    local_of = {}
    for local, i in enumerate(touch_idx, start=1):
        p = cells['pts'][cells['off'][i]:cells['off'][i + 1]]
        rr, cc = draw_polygon(p[:, 1] - ry0, p[:, 0] - rx0, shape=(th, tw))
        lab[rr, cc] = local
        local_of[int(i)] = local
    ring = dilate_nuclei(lab, expand_radius=EXPANSION_PIXELS)

    n_lab = len(touch_idx)
    flat_n, flat_c = lab.ravel(), ring.ravel()
    cnt_n = np.bincount(flat_n, minlength=n_lab + 1).astype(np.float64)
    cnt_c = np.bincount(flat_c, minlength=n_lab + 1).astype(np.float64)
    den_n = np.where(cnt_n == 0, np.nan, cnt_n)
    den_c = np.where(cnt_c == 0, np.nan, cnt_c)

    vals = np.full((n_lab + 1, len(CHANNEL_COLS)), np.nan, np.float32)
    for channels, flat, den in [(NUC_CH, flat_n, den_n), (CYTO_CH, flat_c, den_c)]:
        for c in channels:
            img = np.asarray(z[c, ry0:ry1, rx0:rx1]).ravel().astype(np.float64)
            vals[:, c] = np.bincount(flat, weights=img, minlength=n_lab + 1) / den

    loc = np.fromiter((local_of[int(i)] for i in own_idx), np.int64, len(own_idx))
    return dict(cellID=cells['cid'][own_idx], centroid_x=cells['cx'][own_idx],
                centroid_y=cells['cy'][own_idx], vals=vals[loc])


def open_level0(series):
    """Level 0 of a pyramidal OME-TIFF series as a zarr array (channels, y, x)."""
    z = zarr.open(series.aszarr(level=0), mode='r')
    if isinstance(z, zarr.hierarchy.Group):
        z = z[str(min(int(k) for k in z.array_keys()))]
    return z


def process_slide(stem, pred_dir, seg_dir, cell_dir):
    with tifffile.TiffFile(pred_dir / f'{stem}.ome.tiff') as tf:
        series = tf.series[0]
        n_ch, H, W = series.shape
        assert n_ch == len(CHANNEL_COLS), f'{stem}: expected {len(CHANNEL_COLS)} channels, got {n_ch}'
        z = open_level0(series)
        cells = load_slide_cells(seg_dir / f'{stem}.geojson', H, W)
        chunks = [measure_tile(z, key, cells) for key in tqdm(sorted(cells['owner']), desc=stem[:23],
                                                                unit='tile', leave=False)]

    df = pd.DataFrame(np.concatenate([c['vals'] for c in chunks]), columns=CHANNEL_COLS)
    df.insert(0, 'centroid_y', np.concatenate([c['centroid_y'] for c in chunks]))
    df.insert(0, 'centroid_x', np.concatenate([c['centroid_x'] for c in chunks]))
    df.insert(0, 'cellID', np.concatenate([c['cellID'] for c in chunks]).astype(np.int32))
    df[cfg.MARKERS] = df[cfg.MARKERS].fillna(0).astype(np.float32)
    df = df.sort_values('cellID', kind='stable').reset_index(drop=True)
    out = cell_dir / f'{stem}.parquet'
    # never leave a truncated file; host+pid in the name so two machines meeting on one slide don't collide
    partial = out.with_name(f'{out.name}.{socket.gethostname()}.{os.getpid()}.partial')
    df[['cellID', 'centroid_x', 'centroid_y'] + cfg.MARKERS].to_parquet(partial, index=False)
    os.replace(partial, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--pred-dir', type=Path, default=cfg.PRED_DIR, help='folder of <slide>.ome.tiff')
    parser.add_argument('--seg-dir', type=Path, default=cfg.SEG_DIR, help='folder of <slide>.geojson')
    parser.add_argument('--cell-dir', type=Path, default=cfg.CELL_DIR, help='output folder for <slide>.parquet')
    parser.add_argument('--reverse', action='store_true', help='process slides last to first')
    args = parser.parse_args()

    args.cell_dir.mkdir(parents=True, exist_ok=True)
    stems = sorted((p.stem for p in args.seg_dir.glob('*.geojson')
                    if (args.pred_dir / f'{p.stem}.ome.tiff').exists()), reverse=args.reverse)
    failed = {}
    for stem in tqdm(stems, desc='slides', unit='slide'):
        if (args.cell_dir / f'{stem}.parquet').exists():
            tqdm.write(f'{stem}: already measured, skipping')
            continue
        tqdm.write(f'{stem}: measuring...')
        try:
            process_slide(stem, args.pred_dir, args.seg_dir, args.cell_dir)
        except Exception as exc:
            failed[stem] = repr(exc)
            print(f'FAILED {stem}: {exc!r}')
    print(f'{len(stems) - len(failed)}/{len(stems)} slides measured')


if __name__ == '__main__':
    main()
