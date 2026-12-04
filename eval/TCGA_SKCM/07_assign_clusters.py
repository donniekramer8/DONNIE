"""Assign every TCGA cell to one of the 15 clusters defined on the CODEX ground-truth skin cells.

This is label transfer, not re-clustering. The ground-truth skin cells (343,943 cells, 22 measured
markers) and their cluster labels are the reference. The same transform used to cluster them
(StandardScaler, then PCA, both fitted on the reference) is applied to each TCGA cell, and the
cell takes the majority label of its 15 nearest reference cells in PCA space. A cell's label
therefore never depends on which other slides are processed with it.

Output, one file per slide: <slide>.parquet with cellID, Cluster ('0'-'14').

Usage:
    python 07_assign_clusters.py [--cell-dir DIR] [--cluster-dir DIR]
Slides whose output .parquet already exists are skipped, so a rerun picks up where it stopped.
"""

import argparse
import os
import socket
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

import tcga_config as cfg
from codex_reference import load_reference

K = 15
CHUNK = 4096          # query cells per GPU distance block
SEED = 67


class GpuKNN:
    """Exact k-nearest-neighbour majority vote with the reference held on the GPU."""

    def __init__(self, ref, labels, k=K, chunk=CHUNK):
        self.classes, y = np.unique(labels, return_inverse=True)
        self.k, self.chunk = k, chunk
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if self.device.type == 'cuda':
            self.R = torch.as_tensor(ref, device=self.device)
            self.y = torch.as_tensor(y, device=self.device)
        else:
            print('no GPU: falling back to scikit-learn (slow on whole slides)')
            self.cpu = KNeighborsClassifier(n_neighbors=k, n_jobs=-1).fit(ref, labels)

    @torch.no_grad()
    def predict(self, q):
        q = np.asarray(q, np.float32)
        if self.device.type != 'cuda':
            return self.cpu.predict(q).astype(str)
        qt = torch.as_tensor(q, device=self.device)
        out = torch.empty(len(qt), dtype=torch.long)
        for i in range(0, len(qt), self.chunk):
            d = torch.cdist(qt[i:i + self.chunk], self.R)
            vote = self.y[d.topk(self.k, largest=False).indices]
            out[i:i + self.chunk] = torch.mode(vote, dim=1).values.cpu()
        return self.classes[out.numpy()]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--cell-dir', type=Path, default=cfg.CELL_DIR, help='folder of <slide>.parquet from 06')
    parser.add_argument('--cluster-dir', type=Path, default=cfg.CLUSTER_DIR, help='output folder for <slide>.parquet')
    args = parser.parse_args()

    X_ref, y_ref = load_reference()
    scaler = StandardScaler().fit(X_ref)
    pca = PCA().fit(scaler.transform(X_ref))
    L_ref = pca.transform(scaler.transform(X_ref)).astype(np.float32)
    knn = GpuKNN(L_ref, y_ref)
    print(f'reference: {len(L_ref):,} cells, {len(knn.classes)} clusters, k={K}')

    # alignment check: reference cells should mostly recover their own labels
    idx = np.random.default_rng(SEED).choice(len(L_ref), 50_000, replace=False)
    agree = float((knn.predict(L_ref[idx]) == y_ref[idx]).mean())
    print(f'reference round trip: {agree:.4f}')
    if agree < 0.90:
        raise AssertionError('reference features and labels are misaligned')

    args.cluster_dir.mkdir(parents=True, exist_ok=True)
    classes = sorted(knn.classes, key=int)
    for path in tqdm(sorted(args.cell_dir.glob('*.parquet')), desc='slides', unit='slide'):
        out = args.cluster_dir / path.name
        if out.exists():
            continue
        df = pd.read_parquet(path, columns=['cellID'] + cfg.MARKERS)
        X = np.nan_to_num(df[cfg.MARKERS].to_numpy(np.float32))
        L = pca.transform(scaler.transform(X)).astype(np.float32)
        # never leave a truncated file
        partial = out.with_name(f'{out.name}.{socket.gethostname()}.{os.getpid()}.partial')
        pd.DataFrame({'cellID': df.cellID.to_numpy(np.int32),
                      'Cluster': pd.Categorical(knn.predict(L), categories=classes)}
                     ).to_parquet(partial, index=False)
        os.replace(partial, out)


if __name__ == '__main__':
    main()
