"""
Masked-channel pix2pix training: simulates training on many small antibody panels instead of one
large CODEX panel.

The config.CHANNELS_TO_PREDICT channels are split into k random groups ("panels"). Every H&E tile is
paired once with each group per epoch (N*k samples per epoch), and only that group's channels are
supervised: the L1 loss is masked to them and the discriminator sees the unsupervised channels
zeroed in both real and fake inputs, so the generator gets no gradient on them. k=1 reproduces
standard training (src/train.py) exactly.

Validation is always unmasked (all channels) so runs with different k are directly comparable.

Usage:
    python src/train_masked.py --k 2 --epochs 5 --run_dir experiments/masked_channels/k2
"""
import os
import json
import argparse
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

from model import Pix2PixGenerator_convnext_base, PatchGANDiscriminator256
from dataset import HEIFPairedDataset
import config

CODEX_TAG_INFO = '<CODEX_ROOT>/codex channel tag info.xlsx'


def get_marker_names():
    """Marker names for config.CHANNELS_TO_PREDICT, in model output order."""
    try:
        tags = pd.read_excel(CODEX_TAG_INFO, header=None)
        names = [str(n).rstrip() for n in tags.iloc[:, 1].tolist()]
    except Exception as e:
        print(f"WARNING: could not read marker names ({e}); using channel indices")
        names = [f'ch{i}' for i in range(30)]
    return [names[c] for c in config.CHANNELS_TO_PREDICT]


def make_channel_groups(n_out, k, seed=0):
    """Randomly partition n_out output channels into k groups. Returns a (k, n_out) bool array."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_out)
    masks = np.zeros((k, n_out), dtype=bool)
    for g, idx in enumerate(np.array_split(perm, k)):
        masks[g, idx] = True
    return masks


class MaskedChannelDataset(Dataset):
    """Pairs every tile of `base` with every channel group: index -> (tile = idx % N, group = idx // N)."""
    def __init__(self, base, masks):
        self.base = base
        self.masks = torch.as_tensor(masks, dtype=torch.float32)

    def __len__(self):
        return len(self.base) * len(self.masks)

    def __getitem__(self, idx):
        n = len(self.base)
        he_img, if_img = self.base[idx % n]
        return he_img, if_img, self.masks[idx // n]


def masked_l1(fake, real, m):
    """Mean absolute error over supervised channels only. Equals nn.L1Loss when m is all ones."""
    return (torch.abs(fake - real) * m).sum() / (m.sum() * fake.shape[2] * fake.shape[3])


def generator_loss(netD, he_img, fake_img, if_img, m, criterion_GAN, lambda_L1=100):
    """Masked pix2pix generator loss. Returns (total, GAN term, masked L1 term)."""
    pred_fake = netD(he_img, fake_img * m)
    loss_G_GAN = criterion_GAN(pred_fake, torch.ones_like(pred_fake))
    loss_G_L1 = masked_l1(fake_img, if_img, m)
    return loss_G_GAN + lambda_L1 * loss_G_L1, loss_G_GAN, loss_G_L1


def train():
    parser = argparse.ArgumentParser(description="Masked-channel pix2pix training")
    parser.add_argument('--k', type=int, required=True, help='Number of channel groups (panels)')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--run_dir', type=str, required=True)
    parser.add_argument('--seed', type=int, default=0, help='Seed for channel groups, init and shuffling')
    parser.add_argument('--max_steps', type=int, default=None, help='Stop each epoch after this many steps (smoke test)')
    parser.add_argument('--val_max', type=int, default=None, help='Use only the first N val tiles (smoke test)')
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.run_dir, exist_ok=True)

    n_out = config.N_CHANNELS
    marker_names = get_marker_names()
    masks = make_channel_groups(n_out, args.k, seed=args.seed)
    groups = [[marker_names[c] for c in np.where(m)[0]] for m in masks]
    with open(os.path.join(args.run_dir, 'channel_groups.json'), 'w') as f:
        json.dump({
            'k': args.k,
            'seed': args.seed,
            'channels_to_predict': config.CHANNELS_TO_PREDICT,
            'marker_names': marker_names,
            'group_masks': masks.astype(int).tolist(),
            'groups': groups,
        }, f, indent=2)
    for g, names in enumerate(groups):
        print(f"Group {g} ({len(names)} channels): {names}")

    # Dataset and DataLoader
    train_base = HEIFPairedDataset(csv_file=config.TRAIN_CSV, macenko=config.MACENKO, augment=True)
    train_dataset = MaskedChannelDataset(train_base, masks)
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True,
                              num_workers=config.NUM_WORKERS, pin_memory=True, persistent_workers=True)

    val_dataset = HEIFPairedDataset(csv_file=config.VAL_CSV, macenko=config.MACENKO, augment=False)
    if args.val_max is not None:
        val_dataset = Subset(val_dataset, range(min(args.val_max, len(val_dataset))))
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False,
                            num_workers=config.NUM_WORKERS, pin_memory=True)
    print(f"Train: {len(train_base)} tiles x {args.k} groups = {len(train_dataset)} samples/epoch | Val: {len(val_dataset)} tiles")

    # Models
    netG = Pix2PixGenerator_convnext_base(out_channels=n_out).to(device)
    netD = PatchGANDiscriminator256(in_channels=3 + n_out).to(device)

    # Losses
    criterion_GAN = nn.BCEWithLogitsLoss()
    lambda_L1 = 100

    # Optimizers (constant LR: no decay over these short runs)
    optimizer_G = optim.Adam(netG.parameters(), lr=config.LEARNING_RATE, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(netD.parameters(), lr=config.LEARNING_RATE, betas=(0.5, 0.999))

    history = []
    global_step = 0
    samples_seen = 0

    for epoch in range(args.epochs):
        netG.train()
        netD.train()
        running_g_loss = 0.0
        running_d_loss = 0.0
        running_l1_loss = 0.0
        n_epoch = 0

        pbar = tqdm(train_loader, desc=f'k={args.k} Epoch {epoch+1}/{args.epochs}')
        for step, (he_img, if_img, mask) in enumerate(pbar):
            if args.max_steps is not None and step >= args.max_steps:
                break
            he_img = he_img.to(device, non_blocking=True)
            if_img = if_img.to(device, non_blocking=True)
            m = mask.to(device, non_blocking=True)[:, :, None, None]  # (B, C, 1, 1)
            # Unsupervised channels are zeroed in both real and fake inputs to D, so D can only
            # discriminate on supervised channels and G receives no GAN gradient on the others.
            real_masked = if_img * m

            # --- Train Discriminator ---
            optimizer_D.zero_grad()
            pred_real = netD(he_img, real_masked)
            loss_D_real = criterion_GAN(pred_real, torch.ones_like(pred_real))
            fake_img = netG(he_img).detach()
            pred_fake = netD(he_img, fake_img * m)
            loss_D_fake = criterion_GAN(pred_fake, torch.zeros_like(pred_fake))
            loss_D = 0.5 * (loss_D_real + loss_D_fake)
            loss_D.backward()
            optimizer_D.step()

            # --- Train Generator ---
            optimizer_G.zero_grad()
            fake_img = netG(he_img)
            loss_G, loss_G_GAN, loss_G_L1 = generator_loss(netD, he_img, fake_img, if_img, m, criterion_GAN, lambda_L1)
            loss_G.backward()
            optimizer_G.step()

            bs = he_img.size(0)
            running_g_loss += loss_G.item() * bs
            running_d_loss += loss_D.item() * bs
            running_l1_loss += loss_G_L1.item() * bs
            n_epoch += bs
            global_step += 1
            samples_seen += bs
            pbar.set_postfix({'G': f'{loss_G.item():.4f}', 'D': f'{loss_D.item():.4f}', 'L1': f'{loss_G_L1.item():.4f}'})

        epoch_g_loss = running_g_loss / n_epoch
        epoch_d_loss = running_d_loss / n_epoch
        epoch_l1_loss = running_l1_loss / n_epoch
        print(f"Epoch {epoch+1}/{args.epochs} - G Loss: {epoch_g_loss:.6f} | D Loss: {epoch_d_loss:.6f} | masked L1: {epoch_l1_loss:.6f}")

        # Validation: unmasked, per-channel L1 over all channels
        netG.eval()
        val_abs_sum = torch.zeros(n_out, dtype=torch.float64, device=device)
        n_val_px = 0
        with torch.no_grad():
            for he_img, if_img in tqdm(val_loader, desc='Validation'):
                he_img = he_img.to(device, non_blocking=True)
                if_img = if_img.to(device, non_blocking=True)
                fake_img = netG(he_img)
                val_abs_sum += torch.abs(fake_img - if_img).sum(dim=(0, 2, 3)).double()
                n_val_px += if_img.shape[0] * if_img.shape[2] * if_img.shape[3]
        val_l1_per_channel = (val_abs_sum / n_val_px).cpu().numpy()
        val_l1_loss = float(val_l1_per_channel.mean())
        print(f"Validation L1 Loss (all channels): {val_l1_loss:.6f}")

        row = {
            'k': args.k,
            'epoch': epoch + 1,
            'global_step': global_step,
            'samples_seen': samples_seen,
            'train_masked_l1': epoch_l1_loss,
            'train_g_loss': epoch_g_loss,
            'train_d_loss': epoch_d_loss,
            'val_l1': val_l1_loss,
        }
        row.update({f'val_l1_{name}': v for name, v in zip(marker_names, val_l1_per_channel)})
        history.append(row)
        pd.DataFrame(history).to_csv(os.path.join(args.run_dir, 'history.csv'), index=False)

        # Generator-only checkpoint every epoch, in the format load_model() expects
        torch.save({
            'generator_encoder': config.GENERATOR_MODEL,
            'generator_state_dict': netG.state_dict(),
            'epoch': epoch + 1,
            'k': args.k,
            'channel_groups': masks.astype(int).tolist(),
            'channels_to_predict': config.CHANNELS_TO_PREDICT,
            'val_l1': val_l1_loss,
            'macenko': config.MACENKO,
        }, os.path.join(args.run_dir, f'gen_epoch{epoch+1}.pth'))

    # Full final checkpoint (G + D + optimizers) in case the run is extended later
    torch.save({
        'generator_encoder': config.GENERATOR_MODEL,
        'generator_state_dict': netG.state_dict(),
        'discriminator_state_dict': netD.state_dict(),
        'optimizer_G_state_dict': optimizer_G.state_dict(),
        'optimizer_D_state_dict': optimizer_D.state_dict(),
        'epoch': args.epochs,
        'k': args.k,
        'channel_groups': masks.astype(int).tolist(),
        'macenko': config.MACENKO,
    }, os.path.join(args.run_dir, 'final_full_checkpoint.pth'))


if __name__ == "__main__":
    train()
