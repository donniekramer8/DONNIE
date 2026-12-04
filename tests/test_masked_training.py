"""Quick CPU checks for the masked-channel training logic. Run: python tests/test_masked_training.py"""
import os
import sys
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from train_masked import make_channel_groups, masked_l1, generator_loss, MaskedChannelDataset  # noqa: E402
from model import PatchGANDiscriminator256  # noqa: E402

N = 22
torch.manual_seed(0)

# Groups partition the channels: every channel in exactly one group, sizes as expected
for k, sizes in [(1, [22]), (2, [11, 11]), (3, [8, 7, 7])]:
    masks = make_channel_groups(N, k, seed=0)
    assert masks.shape == (k, N)
    assert (masks.sum(0) == 1).all(), f"k={k}: channel not in exactly one group"
    assert sorted(masks.sum(1).tolist(), reverse=True) == sizes, masks.sum(1)
print("channel groups OK")

# k=1 masked L1 == nn.L1Loss
fake, real = torch.randn(4, N, 16, 16), torch.randn(4, N, 16, 16)
ones = torch.ones(4, N, 1, 1)
assert torch.allclose(masked_l1(fake, real, ones), nn.L1Loss()(fake, real))
print("masked L1 == L1Loss for k=1 OK")

# Unsupervised channels get exactly zero gradient from both L1 and GAN terms
netD = PatchGANDiscriminator256(in_channels=3 + N)
he = torch.randn(2, 3, 256, 256)
real = torch.rand(2, N, 256, 256) * 2 - 1
fake = (torch.rand(2, N, 256, 256) * 2 - 1).requires_grad_(True)
masks = torch.as_tensor(make_channel_groups(N, 2, seed=0), dtype=torch.float32)
m = masks[[0, 1]][:, :, None, None]  # sample 0 uses group 0, sample 1 uses group 1
loss, _, _ = generator_loss(netD, he, fake, real, m, nn.BCEWithLogitsLoss())
loss.backward()
for b in range(2):
    unsup = ~masks[b].bool()
    assert fake.grad[b, unsup].abs().max() == 0, "gradient leaked to unsupervised channels"
    assert fake.grad[b, ~unsup].abs().sum() > 0, "no gradient on supervised channels"
print("zero gradient on unsupervised channels OK")

# Dataset wrapper indexing: idx -> (tile idx % N, group idx // N)
class Toy:
    def __len__(self):
        return 5
    def __getitem__(self, i):
        return torch.tensor(i), torch.tensor(i)
ds = MaskedChannelDataset(Toy(), make_channel_groups(N, 3, seed=0))
assert len(ds) == 15
he_i, _, mk = ds[12]
assert he_i.item() == 2 and torch.equal(mk, ds.masks[2])
print("dataset wrapper OK")
print("ALL CHECKS PASSED")
