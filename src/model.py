import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights, convnext_base, ConvNeXt_Base_Weights, convnext_large, ConvNeXt_Large_Weights

# --- Generator (U-Net with ConvNeXt tiny encoder) ---
class Pix2PixGenerator_convnext_tiny(nn.Module):
    def __init__(self, out_channels=3):
        super().__init__()
        # --- encoder (ConvNeXt Tiny pretrained on ImageNet) ---
        convnext = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        # convnext.features
        # 0: PatchEmbed (stem) — Conv2d(in→96, kernel=4, stride=4) + LayerNorm; outputs 96 x H/4 x W/4
        # 1: Stage-1 blocks       — 3 ConvNeXt blocks, keeps 96→96 at H/4 x W/4
        # 2: Downsample to 192    — LayerNorm + Conv2d(96→192, kernel=2, stride=2); outputs 192 x H/8 x W/8
        # 3: Stage-2 blocks       — 3 ConvNeXt blocks, keeps 192→192 at H/8 x W/8
        # 4: Downsample to 384    — LayerNorm + Conv2d(192→384, kernel=2, stride=2); outputs 384 x H/16 x W/16
        # 5: Stage-3 blocks       — 9 ConvNeXt blocks, keeps 384→384 at H/16 x W/16
        # 6: Downsample to 768    — LayerNorm + Conv2d(384→768, kernel=2, stride=2); outputs 768 x H/32 x W/32
        # 7: Stage-4 blocks       — 3 ConvNeXt blocks, keeps 768→768 at H/32 x W/32

        self.encoder_stem    = convnext.features[0]  # 96 x H/4 x W/4
        self.encoder_stage1  = convnext.features[1]  # 96 x H/4 x W/4

        self.down2           = convnext.features[2]  # 192 x H/8 x W/8
        self.encoder_stage2  = convnext.features[3]  # 192 x H/8 x W/8

        self.down3           = convnext.features[4]  # 384 x H/16 x W/16
        self.encoder_stage3  = convnext.features[5]  # 384 x H/16 x W/16

        self.down4           = convnext.features[6]  # 768 x H/32 x W/32
        self.encoder_stage4  = convnext.features[7]  # 768 x H/32 x W/32

        # decoder blocks with ConvTranspose -> BN -> ReLU
        self.up1 = self._up_block(768, 384)
        self.up2 = self._up_block(768, 192)
        self.up3 = self._up_block(384,  96)
        self.up4 = self._up_block(192,  96)
        self.up5 = self._up_block(192,  64)

        self.final = nn.Conv2d(64, out_channels, 3, 1, 1)
        self.tanh = nn.Tanh()
    
    def _up_block(self, in_ch, out_ch, dropout=False, p=0.5):
        layers = [
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout:
            layers.append(nn.Dropout2d(p))
        return nn.Sequential(*layers)

    def forward(self, x):
        # ENCODE (ConvNeXt Tiny)
        x0 = self.encoder_stem(x)       # (B, 96, H/4, W/4)
        x1 = self.encoder_stage1(x0)    # (B, 96, H/4, W/4)

        x2 = self.down2(x1)             # (B, 192, H/8, W/8)
        x2 = self.encoder_stage2(x2)    # (B, 192, H/8, W/8)

        x3 = self.down3(x2)             # (B, 384, H/16, W/16)
        x3 = self.encoder_stage3(x3)    # (B, 384, H/16, W/16)

        x4 = self.down4(x3)             # (B, 768, H/32, W/32)
        x4 = self.encoder_stage4(x4)    # (B, 768, H/32, W/32)

        # DECODE (U-Net with skip connections)
        # Up-conv + skip connection from x3
        d1 = self.up1(x4)                       # (B, 384, H/16, W/16)
        d1 = torch.cat([d1, x3], dim=1)         # (B, 384+384=768, H/16, W/16)
        
        # Up-conv + skip connection from x2
        d2 = self.up2(d1)                       # (B, 192, H/8, W/8)
        d2 = torch.cat([d2, x2], dim=1)         # (B, 192+192=384, H/8, W/8)
        
        # Up-conv + skip connection from x1
        d3 = self.up3(d2)                       # (B, 96, H/4, W/4)
        d3 = torch.cat([d3, x1], dim=1)         # (B, 96+96=192, H/4, W/4)
        
        # Up-conv + skip connection from x0 (upsampled)
        d4 = self.up4(d3)                       # (B, 96, H/2, W/2)
        x0_up = F.interpolate(x0,
                             scale_factor=2,
                             mode='bilinear',
                             align_corners=False) # (B, 96, H/2, W/2)
        d4 = torch.cat([d4, x0_up], dim=1)      # (B, 96+96=192, H/2, W/2)
        
        # Final up-conv
        d5 = self.up5(d4)                       # (B, 64, H, W)

        # Output layer
        out = self.final(d5)                    # (B, out_channels, H, W)
        return self.tanh(out)
    
# --- Generator (U-Net with ConvNeXt base encoder) ---
# class Pix2PixGenerator_convnext_base(nn.Module):
#     def __init__(self, out_channels=3):
#         super().__init__()
#         # --- encoder (ConvNeXt base pretrained on ImageNet) ---
#         convnext = convnext_base(weights=ConvNeXt_Base_Weights.IMAGENET1K_V1)
#         # convnext.features
#         # 0: PatchEmbed (stem)         — Conv2d(3→128, kernel=4, stride=4) + LayerNorm; outputs 128 × H/4 × W/4
#         # 1: Stage-1 blocks            — 3 ConvNeXt blocks, keeps 128→128 at H/4 × W/4
#         # 2: Downsample to Stage-2     — LayerNorm + Conv2d(128→256, kernel=2, stride=2); outputs 256 × H/8 × W/8
#         # 3: Stage-2 blocks            — 3 ConvNeXt blocks, keeps 256→256 at H/8 × W/8
#         # 4: Downsample to Stage-3     — LayerNorm + Conv2d(256→512, kernel=2, stride=2); outputs 512 × H/16 × W/16
#         # 5: Stage-3 blocks            — 27 ConvNeXt blocks, keeps 512→512 at H/16 × W/16
#         # 6: Downsample to Stage-4     — LayerNorm + Conv2d(512→1024, kernel=2, stride=2); outputs 1024 × H/32 × W/32
#         # 7: Stage-4 blocks            — 3 ConvNeXt blocks, keeps 1024→1024 at H/32 × W/32

#         self.encoder_stem    = convnext.features[0]  # 128 x H/4 x W/4
#         self.encoder_stage1  = convnext.features[1]  # 128 x H/4 x W/4

#         self.down2           = convnext.features[2]  # 256 x H/8 x W/8
#         self.encoder_stage2  = convnext.features[3]  # 256 x H/8 x W/8

#         self.down3           = convnext.features[4]  # 512 x H/16 x W/16
#         self.encoder_stage3  = convnext.features[5]  # 512 x H/16 x W/16

#         self.down4           = convnext.features[6]  # 1024 x H/32 x W/32
#         self.encoder_stage4  = convnext.features[7]  # 1024 x H/32 x W/32

#         # decoder blocks with ConvTranspose -> BN -> ReLU
#         self.up1 = self._up_block(1024, 512)
#         self.up2 = self._up_block(1024, 256)
#         self.up3 = self._up_block(512,  128)
#         self.up4 = self._up_block(256,  128)
#         self.up5 = self._up_block(256,  128)

#         self.final = nn.Conv2d(128, out_channels, 3, 1, 1)
#         self.tanh = nn.Tanh()
    
#     def _up_block(self, in_ch, out_ch, dropout=False, p=0.5):
#         layers = [
#             nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2),
#             nn.BatchNorm2d(out_ch),
#             nn.ReLU(inplace=True),
#         ]
#         if dropout:
#             layers.append(nn.Dropout2d(p))
#         return nn.Sequential(*layers)

#     def forward(self, x):
#         # ENCODE (ConvNeXt Tiny)
#         x0 = self.encoder_stem(x)       # (B, 128, H/4, W/4)
#         x1 = self.encoder_stage1(x0)    # (B, 128, H/4, W/4)

#         x2 = self.down2(x1)             # (B, 256, H/8, W/8)
#         x2 = self.encoder_stage2(x2)    # (B, 256, H/8, W/8)

#         x3 = self.down3(x2)             # (B, 512, H/16, W/16)
#         x3 = self.encoder_stage3(x3)    # (B, 512, H/16, W/16)

#         x4 = self.down4(x3)             # (B, 1024, H/32, W/32)
#         x4 = self.encoder_stage4(x4)    # (B, 1024, H/32, W/32)

#         # DECODE (U-Net with skip connections)
#         # Up-conv + skip connection from x3
#         d1 = self.up1(x4)                       # (B, 512, H/16, W/16)
#         d1 = torch.cat([d1, x3], dim=1)         # (B, 512+512=1024, H/16, W/16)
        
#         # Up-conv + skip connection from x2
#         d2 = self.up2(d1)                       # (B, 256, H/8, W/8)
#         d2 = torch.cat([d2, x2], dim=1)         # (B, 256+256=512, H/8, W/8)
        
#         # Up-conv + skip connection from x1
#         d3 = self.up3(d2)                       # (B, 128, H/4, W/4)
#         d3 = torch.cat([d3, x1], dim=1)         # (B, 128+128=256, H/4, W/4)
        
#         # Up-conv + skip connection from x0 (upsampled)
#         d4 = self.up4(d3)                       # (B, 128, H/2, W/2)
#         x0_up = F.interpolate(x0,
#                              scale_factor=2,
#                              mode='bilinear',
#                              align_corners=False) # (B, 128, H/2, W/2)
#         d4 = torch.cat([d4, x0_up], dim=1)      # (B, 128+128=256, H/2, W/2)
        
#         # Final up-conv
#         d5 = self.up5(d4)                       # (B, 128, H, W)

#         # Output layer
#         out = self.final(d5)                    # (B, out_channels, H, W)
#         return self.tanh(out)

class Pix2PixGenerator_convnext_base(nn.Module):
    def __init__(self, out_channels=3):
        super().__init__()
        convnext = convnext_base(weights=ConvNeXt_Base_Weights.IMAGENET1K_V1)

        self.encoder_stem   = convnext.features[0]
        self.encoder_stage1 = convnext.features[1]
        self.down2          = convnext.features[2]
        self.encoder_stage2 = convnext.features[3]
        self.down3          = convnext.features[4]
        self.encoder_stage3 = convnext.features[5]
        self.down4          = convnext.features[6]
        self.encoder_stage4 = convnext.features[7]

        # --- decoder (ConvNeXt-friendly: GN + GELU, single activation per block) ---
        self.up1 = self._up_block(1024, 512)   # -> concat x3 => 1024
        self.up2 = self._up_block(1024, 256)   # -> concat x2 => 512
        self.up3 = self._up_block(512, 128)    # -> concat x1 => 256
        self.up4 = self._up_block(256, 128)    # -> concat x0_up => 256
        self.up5 = self._up_block(256, 128)

        self.final = nn.Conv2d(128, out_channels, kernel_size=3, stride=1, padding=1)
        self.tanh = nn.Tanh()

    def _up_block(self, in_ch, out_ch, use_upsample_conv=True):
        if use_upsample_conv:
            # Upsample + 3x3 conv (replaces transposed conv)
            return nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.GroupNorm(num_groups=32, num_channels=out_ch),
                nn.GELU()
            )
        else:
            # If you want to keep deconv: just swap BN->GN and ReLU->GELU
            return nn.Sequential(
                nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2),
                nn.GroupNorm(num_groups=32, num_channels=out_ch),
                nn.GELU()
            )

    def forward(self, x):
        # --- encode ---
        x0 = self.encoder_stem(x)
        x1 = self.encoder_stage1(x0)
        x2 = self.encoder_stage2(self.down2(x1))
        x3 = self.encoder_stage3(self.down3(x2))
        x4 = self.encoder_stage4(self.down4(x3))

        # --- decode ---
        d1 = self.up1(x4);                    d1 = torch.cat([d1, x3], dim=1)
        d2 = self.up2(d1);                    d2 = torch.cat([d2, x2], dim=1)
        d3 = self.up3(d2);                    d3 = torch.cat([d3, x1], dim=1)
        d4 = self.up4(d3);  x0_up = F.interpolate(x0, scale_factor=2, mode='bilinear', align_corners=False)
        d4 = torch.cat([d4, x0_up], dim=1)
        d5 = self.up5(d4)

        out = self.final(d5)
        return self.tanh(out)
    
# --- Generator (U-Net with ConvNeXt large encoder) ---
class Pix2PixGenerator_convnext_large(nn.Module):
    def __init__(self, out_channels=3):
        super().__init__()
        # --- encoder (ConvNeXt base pretrained on ImageNet) ---
        convnext = convnext_large(weights=ConvNeXt_Large_Weights.IMAGENET1K_V1)
        # convnext.features
        # 0: PatchEmbed (stem)         — Conv2d(3→192, kernel=4, stride=4) + LayerNorm; outputs 192 × H/4 × W/4
        # 1: Stage-1 blocks            — 3 ConvNeXt blocks, keeps 192→192 at H/4 × W/4
        # 2: Downsample to Stage-2     — LayerNorm + Conv2d(192→384, kernel=2, stride=2); outputs 384 × H/8 × W/8
        # 3: Stage-2 blocks            — 3 ConvNeXt blocks, keeps 384→384 at H/8 × W/8
        # 4: Downsample to Stage-3     — LayerNorm + Conv2d(384→768, kernel=2, stride=2); outputs 768 × H/16 × W/16
        # 5: Stage-3 blocks            — 27 ConvNeXt blocks, keeps 768→768 at H/16 × W/16
        # 6: Downsample to Stage-4     — LayerNorm + Conv2d(768→1536, kernel=2, stride=2); outputs 1536 × H/32 × W/32
        # 7: Stage-4 blocks            — 3 ConvNeXt blocks, keeps 1536→1536 at H/32 × W/32

        self.encoder_stem    = convnext.features[0]  # 192 x H/4 x W/4
        self.encoder_stage1  = convnext.features[1]  # 192 x H/4 x W/4

        self.down2           = convnext.features[2]  # 384 x H/8 x W/8
        self.encoder_stage2  = convnext.features[3]  # 384 x H/8 x W/8

        self.down3           = convnext.features[4]  # 768 x H/16 x W/16
        self.encoder_stage3  = convnext.features[5]  # 768 x H/16 x W/16

        self.down4           = convnext.features[6]  # 1536 x H/32 x W/32
        self.encoder_stage4  = convnext.features[7]  # 1536 x H/32 x W/32

        # decoder blocks with ConvTranspose -> BN -> ReLU
        self.up1 = self._up_block(1536, 768)
        self.up2 = self._up_block(1536, 384)
        self.up3 = self._up_block(768,  192)
        self.up4 = self._up_block(384,  192)
        self.up5 = self._up_block(384,  192)

        self.final = nn.Conv2d(192, out_channels, 3, 1, 1)
        self.tanh = nn.Tanh()
    
    def _up_block(self, in_ch, out_ch, dropout=False, p=0.5):
        layers = [
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout:
            layers.append(nn.Dropout2d(p))
        return nn.Sequential(*layers)

    def forward(self, x):
        # ENCODE (ConvNeXt Tiny)
        x0 = self.encoder_stem(x)       # (B, 192, H/4, W/4)
        x1 = self.encoder_stage1(x0)    # (B, 192, H/4, W/4)

        x2 = self.down2(x1)             # (B, 384, H/8, W/8)
        x2 = self.encoder_stage2(x2)    # (B, 384, H/8, W/8)

        x3 = self.down3(x2)             # (B, 768, H/16, W/16)
        x3 = self.encoder_stage3(x3)    # (B, 768, H/16, W/16)

        x4 = self.down4(x3)             # (B, 1536, H/32, W/32)
        x4 = self.encoder_stage4(x4)    # (B, 1536, H/32, W/32)

        # DECODE (U-Net with skip connections)
        # Up-conv + skip connection from x3
        d1 = self.up1(x4)                       # (B, 768, H/16, W/16)
        d1 = torch.cat([d1, x3], dim=1)         # (B, 768+768=1536, H/16, W/16)
        
        # Up-conv + skip connection from x2
        d2 = self.up2(d1)                       # (B, 384, H/8, W/8)
        d2 = torch.cat([d2, x2], dim=1)         # (B, 384+384=768, H/8, W/8)
        
        # Up-conv + skip connection from x1
        d3 = self.up3(d2)                       # (B, 192, H/4, W/4)
        d3 = torch.cat([d3, x1], dim=1)         # (B, 192+192=384, H/4, W/4)
        
        # Up-conv + skip connection from x0 (upsampled)
        d4 = self.up4(d3)                       # (B, 192, H/2, W/2)
        x0_up = F.interpolate(x0,
                             scale_factor=2,
                             mode='bilinear',
                             align_corners=False) # (B, 192, H/2, W/2)
        d4 = torch.cat([d4, x0_up], dim=1)      # (B, 192+192=384, H/2, W/2)
        
        # Final up-conv
        d5 = self.up5(d4)                       # (B, 192, H, W)

        # Output layer
        out = self.final(d5)                    # (B, out_channels, H, W)
        return self.tanh(out)

# --- 256x256 Base U-Net Generator (no ConvNeXt) ---
class UNetGenerator256(nn.Module):
    def __init__(self, in_channels=3, out_channels=30, features=[64, 128, 256, 512]):
        super().__init__()
        # --- Encoder ---
        self.downs = nn.ModuleList()
        self.pools = nn.ModuleList()
        self.dropouts = nn.ModuleList()

        prev_ch = in_channels
        for i, feat in enumerate(features):
            self.downs.append(self._conv_block(prev_ch, feat))
            self.pools.append(nn.MaxPool2d(kernel_size=2, stride=2))
            # Dropout only at the last encoder stage (Stage 4)
            self.dropouts.append(nn.Dropout(0.5) if i == len(features) - 1 else nn.Identity())
            prev_ch = feat

        # --- Bridge ---
        self.bottleneck = self._conv_block(features[-1], features[-1] * 2)
        self.bridge_dropout = nn.Dropout(0.5)

        # --- Decoder ---
        rev_feats = features[::-1]
        self.ups = nn.ModuleList()
        self.up_convs = nn.ModuleList()
        for feat in rev_feats:
            self.ups.append(nn.ConvTranspose2d(feat * 2, feat, kernel_size=2, stride=2))
            self.up_convs.append(self._conv_block(feat * 2, feat))

        # --- Final output ---
        self.final = nn.Conv2d(features[0], out_channels, kernel_size=1)
        self.tanh = nn.Tanh()

    def _conv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        skips = []
        for down, pool, drop in zip(self.downs, self.pools, self.dropouts):
            x = down(x)
            x = drop(x)  # encoder dropout only at last stage
            skips.append(x)
            x = pool(x)

        x = self.bottleneck(x)
        x = self.bridge_dropout(x)  # bridge dropout
        skips = skips[::-1]

        for up, conv, skip in zip(self.ups, self.up_convs, skips):
            x = up(x)
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:])
            x = torch.cat((skip, x), dim=1)
            x = conv(x)

        out = self.final(x)
        return self.tanh(out)

# --- 128x128 PatchGAN Discriminator ---
class PatchGANDiscriminator128(nn.Module):
    def __init__(self, in_channels=6):
        super().__init__()
        # in_channels: input (3) + target (3) = 6
        def conv_block(in_c, out_c, stride=2, norm=True):
            layers = [nn.Conv2d(in_c, out_c, 4, stride, 1)]
            if norm:
                layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return nn.Sequential(*layers)
        self.model = nn.Sequential(
            conv_block(in_channels, 64, norm=False),   # 128 -> 64
            conv_block(64, 128),                      # 64 -> 32
            conv_block(128, 256),                     # 32 -> 16
            conv_block(256, 512, stride=1),           # 16 -> 16
            nn.Conv2d(512, 1, 4, 1, 1)                # Patch output
        )
    def forward(self, x, y):
        # x: input, y: target or generated
        inp = torch.cat([x, y], dim=1)  # (B, 6, 128, 128)
        return self.model(inp)

# --- 256x256 PatchGAN Discriminator ---
class PatchGANDiscriminator256(nn.Module):
    def __init__(self, in_channels=6):
        super().__init__()
        # in_channels: input (3) + target (3) = 6
        def conv_block(in_c, out_c, stride=2, norm=True):
            layers = [nn.Conv2d(in_c, out_c, kernel_size=4, stride=stride, padding=1)]
            if norm:
                layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return nn.Sequential(*layers)

        self.model = nn.Sequential(
            conv_block(in_channels,  64, norm=False),  # 256 → 128
            conv_block(64,           128),             # 128 → 64
            conv_block(128,          256),             #  64 → 32
            conv_block(256,          512, stride=1),   #  32 → 31
            nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=1)  # 31 → 30
        )

    def forward(self, x, y):
        # x: input image, y: real or generated target
        inp = torch.cat([x, y], dim=1)  # shape: (B, 6, 256, 256)
        return self.model(inp)          # output: (B, 1, 30, 30)
    