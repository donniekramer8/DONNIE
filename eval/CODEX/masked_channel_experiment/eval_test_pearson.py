"""
Pixel-level test Pearson r per channel for the masked-channel experiment (TMA_1667 skin cores).

For every gen_epoch*.pth in each run dir, predicts each held-out skin core with the same tiling /
blending as src/wsi_inference.py and accumulates per-channel running sums, giving Pearson r pooled over
all skin-core pixels (same definition as 8_final_pearsonR_plots.ipynb / 9_1pearson_R_vs_pixel_size.ipynb).
No prediction TIFFs are written.

Also scores the existing 100-epoch full-panel predictions (pix2pix_convnext/, sep-22 model) on the same
channels as a reference ceiling.

Usage (from repo root):
    python eval/CODEX/masked_channel_experiment/eval_test_pearson.py \
        --runs experiments/masked_channels/k1 experiments/masked_channels/k2 experiments/masked_channels/k3 \
        --out experiments/masked_channels/test_pearson.csv
"""
import os
import sys
import re
import glob
import json
import argparse
import numpy as np
import pandas as pd
import torch
import tifffile
from tqdm import tqdm

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'src'))
import config  # noqa: E402
from wsi_inference import load_model, predict_image, get_tissue_mask  # noqa: E402

TMA_PTH = '<CODEX_ROOT>/testing_data/TMA_1667_individual_cores_aligned'
CLINICAL_XLSX = '<CODEX_ROOT>/TMA info/Recent_Melanoma_3_Clinical_Table_08.29.2024.xlsx'
CODEX_TAG_INFO = '<CODEX_ROOT>/codex channel tag info.xlsx'


def get_skin_cores(gt_dir):
    """Skin core filenames (no extension), mapped from the clinical table as in 6_compare_conv_to_unet_pix2pix.ipynb."""
    df = pd.read_excel(CLINICAL_XLSX, sheet_name='Full_TMAJ_Map')
    mapping = {'1': 'K', '2': 'J', '3': 'I', '4': 'H', '5': 'G', '6': 'F', '7': 'E', '8': 'D', '9': 'C', '10': 'B', '11': 'A'}
    col_num_mapping = {str(i): str(16 - i) for i in range(1, 16)}
    file_names = {f.split('.tif')[0] for f in os.listdir(gt_dir) if f.endswith('.tif')}
    skin = []
    for _, row in df.iterrows():
        f_name = f"TMA_{row['ArrayBlockID']}_{mapping[str(row['Y'])]}-{col_num_mapping[str(row['X'])]}"
        if f_name in file_names and row['TissueTypeID'] == 'Skin':
            skin.append(f_name)
    return sorted(set(skin))


class PearsonAccumulator:
    """Per-channel running sums for pooled Pearson r without storing pixels."""
    def __init__(self, n_channels):
        self.n = np.zeros(n_channels)
        self.sx = np.zeros(n_channels)
        self.sy = np.zeros(n_channels)
        self.sxx = np.zeros(n_channels)
        self.syy = np.zeros(n_channels)
        self.sxy = np.zeros(n_channels)

    def update(self, gt, pred):
        # gt, pred: (H, W, C) uint8
        for c in range(gt.shape[2]):
            x = gt[..., c].ravel().astype(np.float64)
            y = pred[..., c].ravel().astype(np.float64)
            self.n[c] += x.size
            self.sx[c] += x.sum()
            self.sy[c] += y.sum()
            self.sxx[c] += np.dot(x, x)
            self.syy[c] += np.dot(y, y)
            self.sxy[c] += np.dot(x, y)

    def r(self):
        num = self.n * self.sxy - self.sx * self.sy
        den = np.sqrt((self.n * self.sxx - self.sx ** 2) * (self.n * self.syy - self.sy ** 2))
        return num / den


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', nargs='+', required=True, help='Run dirs containing gen_epoch*.pth')
    parser.add_argument('--out', required=True, help='Output CSV')
    parser.add_argument('--reference_dir', default=os.path.join(TMA_PTH, 'pix2pix_convnext'),
                        help="Existing 30-ch predictions to score as a reference ('' to skip)")
    parser.add_argument('--max_cores', type=int, default=None, help='Only use the first N skin cores (smoke test)')
    parser.add_argument('--models_per_pass', type=int, default=5, help='Checkpoints stitched together per core (caps RAM: ~0.6 GB each)')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--overlap', type=float, default=0.2)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    channels = config.CHANNELS_TO_PREDICT
    tags = pd.read_excel(CODEX_TAG_INFO, header=None)
    all_names = [str(n).rstrip() for n in tags.iloc[:, 1].tolist()]
    marker_names = [all_names[c] for c in channels]

    # (run_name, k, epoch, checkpoint path)
    ckpts = []
    for run in args.runs:
        with open(os.path.join(run, 'channel_groups.json')) as f:
            k = json.load(f)['k']
        for p in glob.glob(os.path.join(run, 'gen_epoch*.pth')):
            epoch = int(re.search(r'gen_epoch(\d+)\.pth', p).group(1))
            ckpts.append((os.path.basename(os.path.normpath(run)), k, epoch, p))
    ckpts.sort(key=lambda t: (t[1], t[2]))
    print(f"{len(ckpts)} checkpoints: " + ', '.join(f'{r}/e{e}' for r, _, e, _ in ckpts))

    he_dir = os.path.join(TMA_PTH, 'HE')
    gt_dir = os.path.join(TMA_PTH, 'IF')
    cores = get_skin_cores(gt_dir)
    if args.max_cores is not None:
        cores = cores[:args.max_cores]
    print(f"{len(cores)} skin cores")

    accs = [PearsonAccumulator(len(channels)) for _ in ckpts]
    ref_acc = PearsonAccumulator(len(channels)) if args.reference_dir else None
    chunks = [list(range(i, min(i + args.models_per_pass, len(ckpts)))) for i in range(0, len(ckpts), args.models_per_pass)]

    # All generators stay on the GPU (~350 MB each); only the stitch buffers are chunked
    models = [load_model(p, device) for _, _, _, p in tqdm(ckpts, desc='Loading checkpoints')]

    tile_size = config.IMAGE_SIZE
    for core in tqdm(cores, desc='Cores'):
        he = tifffile.imread(os.path.join(he_dir, core + '.tif'))[..., :3]
        gt = tifffile.imread(os.path.join(gt_dir, core + '.tif'))[..., channels]
        tissue_mask = get_tissue_mask(he)  # same defaults as wsi_inference.py
        for chunk in chunks:
            preds = predict_image([models[i] for i in chunk], he, tile_size, args.overlap, batch_size=args.batch_size,
                                  tissue_mask=tissue_mask, device=device)
            for i, pred in zip(chunk, preds):
                accs[i].update(gt, pred)
            del preds
        if ref_acc is not None:
            ref = tifffile.imread(os.path.join(args.reference_dir, core + '.tif'))[..., channels]
            ref_acc.update(gt, ref)

    rows = []
    for (run, k, epoch, _), acc in zip(ckpts, accs):
        for c, name, r in zip(channels, marker_names, acc.r()):
            rows.append({'run': run, 'k': k, 'epoch': epoch, 'channel_idx': c, 'marker': name, 'r': r})
    if ref_acc is not None:
        for c, name, r in zip(channels, marker_names, ref_acc.r()):
            rows.append({'run': 'sep22_full_panel_reference', 'k': 1, 'epoch': 46, 'channel_idx': c, 'marker': name, 'r': r})
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(df.groupby(['run', 'epoch'])['r'].mean().round(4).to_string())
    print(f"Saved {args.out}")


if __name__ == '__main__':
    main()
