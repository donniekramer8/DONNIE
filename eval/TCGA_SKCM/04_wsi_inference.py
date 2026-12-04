"""Run DONNIE on whole-slide H&E images and save the predicted 22-channel mxIF as OME-TIFF.

Each slide is read at the pyramid level closest to the model's training resolution and shrunk by
an integer factor to ~0.5 um/px. Background tiles are skipped with a tissue mask, the rest are
predicted with 20% overlap and blended with a partition-of-unity window, and the stitched result
is written as a pyramidal OME-TIFF whose PhysicalSizeX is the slide's own output resolution.

The whole downscaled slide and its 22-channel output buffer are held in RAM. Before each slide the
peak memory is estimated. A slide that would not fit is cropped to the largest window that does,
centred on the tissue's centre of mass (or to the tissue's bounding box when that already fits), so
the most tissue possible is still predicted. Every crop is listed in inference_cropped.csv in the
output folder, with its box in level-0 pixels of the source slide and the fraction of the slide's
tissue it keeps. With --no_crop, slides that would not fit are skipped instead and listed in
inference_skipped.csv.

Usage (main environment):
    python 04_wsi_inference.py <folder of .svs, searched recursively> <output folder> \
        --model <checkpoint.pth> --batch_size 64
"""

import sys
from pathlib import Path

import tcga_config as cfg

sys.path.insert(0, str(cfg.SRC_DIR))  # DONNIE model definitions and config

import tifffile
import numpy as np
import argparse
import os
import config
from tqdm import tqdm
import torch
import gc
from torchvision import transforms as T
from PIL import Image
from model import Pix2PixGenerator_convnext_tiny, Pix2PixGenerator_convnext_base, Pix2PixGenerator_convnext_large, UNetGenerator256

from utils import get_mackeno_normHE
from concurrent.futures import ThreadPoolExecutor

import pyvips
import psutil

def get_mpp(img):
    """
    Try to read microns-per-pixel (pixel width) from an openslide-loaded
    pyvips image. Returns float mpp or None if unavailable.
    """
    fields = set(img.get_fields())
    # openslide exposes mpp-x directly (microns per pixel)
    for key in ("openslide.mpp-x", "openslide.mpp-y"):
        if key in fields:
            try:
                return float(img.get(key))
            except Exception:
                pass
    # Fall back to TIFF resolution (pixels per unit) if present
    if "xres" in fields and "resolution-unit" in fields:
        try:
            xres = float(img.get("xres"))  # pixels per mm (pyvips uses px/mm)
            if xres > 0:
                return 1000.0 / xres  # mm/px -> microns/px
        except Exception:
            pass
    return None


def read_npdi(pth, level=0, target_mpp=None, crop=None):
    """Read an openslide WSI, downscaling toward target_mpp during load.

    When a total downscale factor > 1 is needed, we read the highest pyramid
    level whose downsample is <= that factor (OpenSlide decodes only that level,
    not full res), then apply any residual shrink in pyvips *before* pulling the
    pixels into RAM. So the full-resolution image is never materialized in numpy.

    crop: optional (left, top, width, height) in level-0 pixels. The region is cut
    out lazily, before any pixels are decoded, so only the crop is held in RAM.

    Returns (arr, mpp, applied_factor) where applied_factor is the total
    downscale relative to level 0 (level_downsample * residual_shrink).
    """
    base = pyvips.Image.openslideload(pth, level=level)  # lazy; metadata only so far
    mpp = get_mpp(base)

    factor = 1
    if target_mpp is not None and mpp is not None:
        factor = max(1, int(round(target_mpp / mpp)))

    if factor <= 1:
        img = base
        applied = 1
    else:
        # Pick the highest openslide level whose (level-0-relative) downsample is
        # still <= the desired factor, so we start from the smallest decode that
        # doesn't overshoot the target resolution.
        best_level, best_ds = level, 1
        try:
            n_levels = int(base.get('openslide.level-count'))
            for L in range(n_levels):
                ds = int(round(float(base.get(f'openslide.level[{L}].downsample'))))
                if ds <= factor and ds > best_ds:
                    best_level, best_ds = L, ds
        except Exception:
            best_level, best_ds = level, 1  # no pyramid info: shrink from base

        img = base if best_level == level else pyvips.Image.openslideload(pth, level=best_level)
        residual = max(1, int(round(factor / best_ds)))
        if residual > 1:
            # resize (separable kernel) is ~7x faster than shrink on tiled-JPEG
            # SVS, for the same downscale. Same streaming, far less CPU.
            img = img.resize(1.0 / residual)
        applied = best_ds * residual
        print(f"Reading level {best_level} (downsample {best_ds}x) + {residual}x resize "
              f"-> {applied}x total (target factor {factor})")

    if crop is not None:
        left, top, width, height = (int(round(v / applied)) for v in crop)
        left, top = min(left, img.width - 1), min(top, img.height - 1)
        img = img.crop(left, top, min(width, img.width - left), min(height, img.height - top))

    # Ensure 8-bit RGB (drop the openslide alpha band so we don't carry/resize
    # a 4th channel we immediately discard downstream).
    if img.format != "uchar":
        img = img.cast("uchar")
    if img.bands == 4:
        img = img.flatten(background=255)  # composite over white, -> 3 bands
    elif img.bands not in (3, 4):
        img = img.colourspace("srgb")

    # Materialize in RAM (only the chosen level, already resized).
    buf = img.write_to_memory()
    arr = np.ndarray(
        buffer=buf,
        dtype=np.uint8,
        shape=(img.height, img.width, img.bands),
    )

    return arr, mpp, applied


def grid_shape(h, w, tile_size, overlap):
    """
    Returns the (padded_h, padded_w) of the smallest regular tile grid covering
    an (h, w) image: dimensions of the form tile_size + k*stride, k >= 0.

    A regular grid is what lets the blend window be a partition of unity, so the
    stitched buffer needs no separate weight matrix and no normalization pass.
    """
    ol = int(round(tile_size * overlap))
    stride = tile_size - ol

    def grid_size(n):
        if n <= tile_size:
            return tile_size
        k = int(np.ceil((n - tile_size) / stride))
        return tile_size + k * stride

    return grid_size(h), grid_size(w)


def get_tissue_mask(image, downscale=8, g_thresh=170):
    """
    Boolean tissue mask at 1/downscale resolution from an in-memory H&E RGB array.

    Background in H&E is near-white (high green channel); tissue is darker, so
    green < g_thresh marks tissue. A small dilation grows the mask to catch faint
    tissue edges. The mask is kept at thumbnail resolution (never upsampled to
    full res) so no large per-image buffer is ever allocated.
    """
    from skimage.morphology import binary_dilation, disk

    thumb = image[::downscale, ::downscale]
    mask = thumb[..., 1] < g_thresh
    mask = binary_dilation(mask, disk(2))
    return mask


def save_qc_mask(image, mask, downscale, out_dir, base_name):
    """
    Write a low-quality QC JPEG showing which tissue was kept.

    Renders the H&E thumbnail with non-tissue regions darkened so the tissue
    detection can be eyeballed. Creates out_dir if it doesn't exist.
    """
    os.makedirs(out_dir, exist_ok=True)
    thumb = image[::downscale, ::downscale][..., :3].astype(np.float32)
    thumb[~mask] *= 0.25  # darken background for visual QC
    overlay = np.clip(thumb, 0, 255).astype(np.uint8)
    qc_path = os.path.join(out_dir, f"{base_name}_tissue_qc.jpg")
    Image.fromarray(overlay).save(qc_path, quality=40)
    print(f"Saved tissue-mask QC: {qc_path}")
    return qc_path


def tile_wsi(image, tile_size, overlap, tissue_mask=None, tissue_downscale=8, tissue_threshold=0.05):
    """
    Tiles the image on a regular stride grid sized by grid_shape(). Grid cells
    that run past the image edge are edge-replicated per tile, so no full-size
    padded copy of the WSI is ever materialized.

    If a (thumbnail-resolution) tissue_mask is given, grid cells whose tissue
    fraction is below tissue_threshold are dropped — the model never runs on
    them and they stay black (background) in the output. The kept set is dilated
    by one ring first so every tile overlapping real tissue keeps all four
    neighbors; this makes the border-clamped partition-of-unity blend exact on
    tissue and pushes skip seams one tile into background (see make_window).

    Returns a list of (tile, (x, y)) for kept tiles, (x, y) = top-left corner.
    """
    from scipy.ndimage import binary_dilation

    ol = int(round(tile_size * overlap))
    stride = tile_size - ol
    h, w = image.shape[:2]
    grid_h, grid_w = grid_shape(h, w, tile_size, overlap)
    ys = list(range(0, grid_h - tile_size + 1, stride))
    xs = list(range(0, grid_w - tile_size + 1, stride))

    if tissue_mask is not None:
        # Decide keep/skip per grid cell from the thumbnail-resolution mask,
        # then dilate the kept set by one ring so tissue tiles keep every
        # neighbor and skip seams land in background.
        keep = np.zeros((len(ys), len(xs)), dtype=bool)
        for row, y in enumerate(ys):
            my0 = y // tissue_downscale
            my1 = max(my0 + 1, (y + tile_size) // tissue_downscale)
            for col, x in enumerate(xs):
                mx0 = x // tissue_downscale
                mx1 = max(mx0 + 1, (x + tile_size) // tissue_downscale)
                region = tissue_mask[my0:my1, mx0:mx1]
                keep[row, col] = region.size > 0 and region.mean() >= tissue_threshold
        keep = binary_dilation(keep, iterations=1)  # one-tile ring around tissue
    else:
        keep = np.ones((len(ys), len(xs)), dtype=bool)

    coords = [(x, y)
              for row, y in enumerate(ys)
              for col, x in enumerate(xs)
              if keep[row, col]]
    if tissue_mask is not None:
        total = keep.size
        skipped = total - len(coords)
        print(f"Tissue masking: kept {len(coords)} tiles, skipped {skipped} background tiles "
              f"({100 * skipped / max(total, 1):.1f}% skipped)")
    return coords


def cut_tile(image, x, y, tile_size):
    """Cut one tile at (x, y) from the image, edge-padding if it runs past the edge.

    Tiles are cut on demand at inference time rather than pre-materialized into a
    list, so we never hold a second (overlapping, ~1.5x) copy of the whole slide
    alongside the decoded image.
    """
    h, w = image.shape[:2]
    y_end = min(y + tile_size, h)
    x_end = min(x + tile_size, w)
    tile = image[y:y_end, x:x_end]
    if tile.shape[0] != tile_size or tile.shape[1] != tile_size:
        pad_spec = [(0, tile_size - tile.shape[0]), (0, tile_size - tile.shape[1])]
        if image.ndim == 3:
            pad_spec.append((0, 0))
        tile = np.pad(tile, pad_spec, mode='edge')
    return tile


def make_window(tile_size, ol, x, y, w, h):
    """
    Builds the partition-of-unity blend window for the tile at top-left (x, y).

    Interior overlaps use a linear 0->1 Bartlett ramp: two overlapping tiles'
    ramps sum to exactly 1, so the accumulated image needs no weight buffer.
    On image borders there is no neighbor to blend with, so the outward-facing
    ramp is clamped to 1 to avoid attenuating the slide edge to black.

    Tissue masking never breaks this: kept tiles are dilated by one ring (see
    tile_wsi), so every tile that overlaps real tissue still has all four
    neighbors present and sums to exactly 1. Skip seams fall one tile inside
    background, where the outward ramp fades a near-zero prediction to zero and
    the slight under-coverage is invisible. A separable ramp cannot be clamped
    per-axis at an interior skip seam without overcounting the missing corner,
    so we rely on the dilation ring rather than clamping there.
    Returns a (tile_size, tile_size, 1) float16 window.
    """
    r = np.linspace(0.0, 1.0, ol, dtype=np.float32)  # Bartlett ramp, sums to 1

    def axis_win(pos, extent):
        wl = np.ones(tile_size, dtype=np.float32)
        wl[:ol] = r            # ramp up on the leading edge
        wl[-ol:] = r[::-1]     # ramp down on the trailing edge
        if pos == 0:
            wl[:ol] = 1.0      # image border: no left/top neighbor
        if pos + tile_size >= extent:
            wl[-ol:] = 1.0     # image border: no right/bottom neighbor
        return wl

    wx = axis_win(x, w)
    wy = axis_win(y, h)
    return np.outer(wy, wx).astype(np.float32)[..., None]


def numpy_to_vips(arr, crop_h=None, crop_w=None):
    """Wrap a single-band uint8 numpy array (H, W) as a pyvips image without a copy,
    optionally cropped (lazily, in vips) to the top-left crop_h x crop_w."""
    h, w = arr.shape
    arr = np.ascontiguousarray(arr)
    im = pyvips.Image.new_from_memory(arr.data, w, h, 1, "uchar")
    if crop_h is not None and (crop_h, crop_w) != (h, w):
        im = im.crop(0, 0, crop_w, crop_h)
    return im


def save_ome_tiff(stack, out_path, physical_size=0.4416, out_hw=None):
    """
    Build an OME-TIFF C-stack directly from an in-memory (C, H, W) uint8 array.

    Each channel is a single-band page, joined horizontally with page-height
    metadata + OME XML so readers (QuPath) interpret the strip as a C dimension.
    Avoids the per-channel TIFF round-trip to disk. Channels are wrapped in place
    (no copies) and cropped to out_hw = (H, W) lazily inside vips.
    """
    image_height, image_width = out_hw if out_hw is not None else stack.shape[1:]
    imobjs = [numpy_to_vips(stack[c], image_height, image_width) for c in range(stack.shape[0])]
    zlen = len(imobjs)

    comp = pyvips.Image.arrayjoin(imobjs, across=1).copy()
    comp.set_type(pyvips.GValue.gint_type, "page-height", image_height)
    comp.set_type(pyvips.GValue.gstr_type, "image-description",
                  f"""<?xml version="1.0" encoding="UTF-8"?>
    <OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06"
        xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
        xsi:schemaLocation="http://www.openmicroscopy.org/Schemas/OME/2016-06 http://www.openmicroscopy.org/Schemas/OME/2016-06/ome.xsd">
        <Image ID="Image:0">
            <Pixels DimensionOrder="XYCZT"
                    ID="Pixels:0"
                    SizeC="{zlen}"
                    SizeT="1"
                    SizeX="{image_width}"
                    SizeY="{image_height}"
                    SizeZ="1"
                    Type="uint8"
                    PhysicalSizeX="{physical_size}"
                    PhysicalSizeXUnit="µm"
                    PhysicalSizeY="{physical_size}"
                    PhysicalSizeYUnit="µm"
                    PhysicalSizeZ="4"
                    PhysicalSizeZUnit="µm">
            </Pixels>
        </Image>
    </OME>""")

    print(f"Saving OME-TIFF ({zlen} channels) to: {out_path}")
    if image_width < 512 or image_height < 512:
        comp.tiffsave(out_path, compression='lzw', bigtiff=True)
    else:
        comp.tiffsave(out_path, compression='lzw', tile=True,
                      tile_width=512, tile_height=512,
                      pyramid=True, subifd=True, bigtiff=True)


def load_model(checkpoint_path, device):
    """Load a generator, building it at the checkpoint's true output width.

    The checkpoint stores how many channels the model was trained to emit (its
    final conv's out_channels). We build the model to match that width so the
    state_dict always loads, even when config.CHANNELS_TO_PREDICT selects a
    subset for saving. Returns (model, ckpt_out_channels).
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    gen_encoder = checkpoint['generator_encoder']
    state = checkpoint['generator_state_dict']
    # The checkpoint's real output width — not config.N_CHANNELS, which may be a
    # smaller subset we only want to save.
    ckpt_out_channels = state['final.weight'].shape[0]
    if gen_encoder == 'convnext_tiny':
        model = Pix2PixGenerator_convnext_tiny(out_channels=ckpt_out_channels)
    elif gen_encoder == 'convnext_base':
        model = Pix2PixGenerator_convnext_base(out_channels=ckpt_out_channels)
    elif gen_encoder == 'convnext_large':
        model = Pix2PixGenerator_convnext_large(out_channels=ckpt_out_channels)
    elif gen_encoder == 'UNet_no_convnext':
        model = UNetGenerator256(out_channels=ckpt_out_channels)
    else:
        raise ValueError(f"Unknown GENERATOR_MODEL: {gen_encoder}. Supported: 'convnext_tiny', 'convnext_base', 'convnext_large', 'UNet_no_convnext'.")
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, ckpt_out_channels


def process_tile(args):
    tile, x, y, config, INFER_H_VECTOR_OD, INFER_E_VECTOR_OD, TRAINING_H_VECTOR_OD, TRAINING_E_VECTOR_OD, transform = args
    tile_img = Image.fromarray(tile.astype(np.uint8))
    if config.MACENKO:
        tile_img = get_mackeno_normHE(tile_img, INFER_H_VECTOR_OD, INFER_E_VECTOR_OD, TRAINING_H_VECTOR_OD, TRAINING_E_VECTOR_OD)
    tile_tensor = transform(tile_img)
    return tile_tensor, (x, y)


WSI_EXTENSIONS = ('.tif', '.tiff', '.ndpi', '.svs')
SKIPPED = []  # (slide, estimated GB, budget GB) for every slide the memory check skipped
CROPPED = []  # (slide, left, top, width, height, % tissue kept, full GB, cropped GB, budget GB)

# We cannot catch the OOM killer's SIGKILL, so instead we estimate peak RAM
# before reading each slide and skip it if it won't fit. This headroom is the
# fraction of currently-available RAM the estimate must stay under.
MEMORY_SAFETY_FRACTION = 0.85


def probe_slide_dims(input_path, level):
    """Cheaply read (height, width) of a slide without decoding pixels.
    Returns (h, w) or None if the dimensions can't be determined up front."""
    input_lower = input_path.lower()
    try:
        if input_lower.endswith('.ndpi') or input_lower.endswith('.svs'):
            img = pyvips.Image.openslideload(input_path, level=level)
            return img.height, img.width
        if input_lower.endswith('.tif') or input_lower.endswith('.tiff'):
            with tifffile.TiffFile(input_path) as tf:
                page = tf.series[0].pages[0]
                return page.imagelength, page.imagewidth
        with Image.open(input_path) as im:
            w, h = im.size
            return h, w
    except Exception as e:
        print(f"Could not probe dimensions for {input_path}: {e}")
        return None


def estimate_peak_bytes(h, w, mpp, args):
    """Estimate peak RAM (bytes) process_slide needs for a slide of size (h, w).

    Accounts for the decoded RGB image and, after per-slide downscaling, the
    grid-sized uint8 'stitched' accumulator that dominates memory use. The
    partition-of-unity blend accumulates directly in uint8 (no weight buffer and
    no float->uint8 conversion pass), so the accumulator is 1 byte/channel-pixel.
    """
    n_channels = config.N_CHANNELS

    # Downscaled output dimensions drive both the decoded image (read_npdi
    # downscales during load) and the stitched accumulator.
    factor = 1
    if mpp is not None:
        factor = max(1, int(round(args.target_mpp / mpp)))
    out_h, out_w = h // factor, w // factor

    # Decoded input image (uint8 RGB) at output resolution, held until tiling
    # finishes. Full res is never materialized in numpy (shrunk in pyvips).
    image_bytes = out_h * out_w * 3

    # stitched: (grid ~ out_h*out_w)*C uint8 (1 byte). It is channel-first, so
    # each channel is handed to the writer in place (no copy at save time); the
    # extra plane covers vips' pyramid/write buffers.
    accum_bytes = out_h * out_w * n_channels + out_h * out_w

    # Tiles are cut from the image on demand (only batch_size exist at once), so
    # the tile list holds coordinates only -- negligible next to the buffers above.
    return int((image_bytes + accum_bytes) * 1.15)  # 15% slack


def plan_crop(input_path, level, mpp, args, budget):
    """Largest level-0 crop (left, top, width, height) whose estimated peak RAM fits the budget.

    Tissue is found on the slide's lowest-resolution pyramid level with the same green-channel
    threshold used for tile masking. If the tissue bounding box fits, it is the crop. Otherwise the
    crop keeps the bounding box's aspect ratio and is scaled down to the largest area that fits, then
    placed where it holds the most tissue; ties go to the position closest to the tissue's centre of
    mass. For one contiguous piece of tissue this centres the crop on the tissue; for scattered
    fragments it avoids landing in the empty space between them.
    Returns (crop, fraction of tissue pixels inside the crop).
    """
    base = pyvips.Image.openslideload(input_path, level=level)
    n_levels = int(base.get('openslide.level-count'))
    low = pyvips.Image.openslideload(input_path, level=n_levels - 1)
    ds = float(base.get(f'openslide.level[{n_levels - 1}].downsample'))
    thumb = np.ndarray(buffer=low.write_to_memory(), dtype=np.uint8,
                       shape=(low.height, low.width, low.bands))[..., :3]
    mask = get_tissue_mask(thumb, downscale=1, g_thresh=args.g_thresh)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        raise ValueError('no tissue found on the thumbnail')

    # tissue bounding box and centre of mass, in level-0 pixels
    y0, y1, x0, x1 = ys.min() * ds, (ys.max() + 1) * ds, xs.min() * ds, (xs.max() + 1) * ds
    cy, cx = ys.mean() * ds, xs.mean() * ds
    box_h, box_w = y1 - y0, x1 - x0

    # largest level-0 area whose peak estimate fits: estimate_peak_bytes is linear in area
    per_px = estimate_peak_bytes(1000, 1000, mpp, args) / 1e6
    max_area = budget / per_px
    scale = min(1.0, float(np.sqrt(max_area / (box_h * box_w))))
    h, w = box_h * scale, box_w * scale
    if scale == 1.0:
        crop = tuple(int(v) for v in (x0, y0, w, h))
        return crop, 1.0

    # tissue inside every window position on the thumbnail, from a summed-area table
    wh, ww = max(1, int(h // ds)), max(1, int(w // ds))
    sat = np.pad(mask.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    inside = sat[wh:, ww:] - sat[:-wh, ww:] - sat[wh:, :-ww] + sat[:-wh, :-ww]
    ty, tx = np.mgrid[0:inside.shape[0], 0:inside.shape[1]]
    dist = (ty + wh / 2 - cy / ds) ** 2 + (tx + ww / 2 - cx / ds) ** 2
    best = np.flatnonzero(inside.ravel() == inside.max())
    ty0, tx0 = np.unravel_index(best[np.argmin(dist.ravel()[best])], inside.shape)

    crop = (int(tx0 * ds), int(ty0 * ds), int(w), int(h))
    return crop, float(inside[ty0, tx0] / mask.sum())


def process_slide(input_path, output_path, args, model, device, transform,
                  training_H_VECTOR_OD, training_E_VECTOR_OD,
                  infer_H_VECTOR_OD, infer_E_VECTOR_OD, select_idx=None):
    """Run inference on a single WSI and write the stitched prediction.

    Returns True if the slide was processed, False if it was skipped because it
    would not fit in the available RAM (only with --no_crop, or when it cannot be cropped).
    """
    tile_size = getattr(config, 'IMAGE_SIZE', 128)
    overlap = args.overlap

    # Pre-flight RAM check: estimate peak usage and skip if it won't fit,
    # rather than risk being SIGKILLed by the OOM killer mid-slide.
    mpp = None
    crop = None
    dims = probe_slide_dims(input_path, args.level)
    if dims is not None and not args.no_memory_check:
        # Read mpp up front (svs/ndpi) so the downscale estimate is accurate.
        if input_path.lower().endswith(('.ndpi', '.svs')):
            try:
                mpp = get_mpp(pyvips.Image.openslideload(input_path, level=args.level))
            except Exception:
                mpp = None
        need = estimate_peak_bytes(dims[0], dims[1], mpp, args)
        avail = psutil.virtual_memory().available
        budget = int(avail * args.memory_fraction)
        print(f"Estimated peak RAM: {need / 1e9:.1f} GB; "
              f"available: {avail / 1e9:.1f} GB (budget {budget / 1e9:.1f} GB)")
        can_crop = input_path.lower().endswith(('.ndpi', '.svs'))
        if need > budget and not args.no_crop and can_crop:
            crop, kept = plan_crop(input_path, args.level, mpp, args, budget)
            need_crop = estimate_peak_bytes(crop[3], crop[2], mpp, args)
            print(f"CROPPING {os.path.basename(input_path)} to {crop[2]}x{crop[3]} px at "
                  f"({crop[0]}, {crop[1]}) (level 0): keeps {100 * kept:.1f}% of the tissue, "
                  f"estimated {need_crop / 1e9:.1f} GB")
            CROPPED.append((os.path.basename(input_path), *crop, round(100 * kept, 1),
                            round(need / 1e9, 1), round(need_crop / 1e9, 1), round(budget / 1e9, 1)))
        elif need > budget:
            print(f"SKIPPING {os.path.basename(input_path)}: estimated "
                  f"{need / 1e9:.1f} GB exceeds budget {budget / 1e9:.1f} GB. "
                  f"Raise --memory_fraction (currently {args.memory_fraction}) or pass "
                  f"--no_memory_check to attempt it anyway, free up RAM, or run this slide on its own.")
            SKIPPED.append((os.path.basename(input_path), round(need / 1e9, 1), round(budget / 1e9, 1)))
            return False

    print(f"Reading image: {input_path}")
    input_lower = input_path.lower()
    mpp = None
    factor = 1
    if input_lower.endswith('.tif') or input_lower.endswith('.tiff'):
        image = tifffile.imread(input_path)
    elif input_lower.endswith('.ndpi') or input_lower.endswith('.svs'):
        # read_npdi downscales toward target_mpp during load (pyramid level +
        # streaming shrink), so the full-res image is never held in RAM.
        image, mpp, factor = read_npdi(input_path, level=args.level, target_mpp=args.target_mpp,
                                       crop=crop)
        if mpp is not None:
            print(f"Input mpp={mpp:.4f}, target mpp={args.target_mpp}: "
                  f"downscaled {factor}x (-> ~{mpp * factor:.4f} mpp)")
        else:
            print("No mpp metadata found; skipping resolution scaling.")
    else:
        image = np.array(Image.open(input_path))
    if image.shape[-1] == 4:
        image = image[..., :3]  # Drop alpha
    print(f"Image shape: {image.shape}")

    # Physical pixel size of the output = input mpp * downscale factor, so OME
    # metadata reflects the actual saved resolution. Fall back to the CLI value.
    out_mpp = mpp * factor if mpp is not None else args.physical_size

    orig_h, orig_w = image.shape[:2]
    n_channels = config.N_CHANNELS
    blend = args.blend

    # Tile onto a regular grid so the blend window is a partition of unity (no
    # per-image weight buffer / normalization pass needed). Grid cells past the
    # image edge are padded per-tile, so no full-size padded copy is made.
    grid_h, grid_w = grid_shape(orig_h, orig_w, tile_size, overlap)
    print(f"Grid shape: {grid_h}x{grid_w} (orig {orig_h}x{orig_w})")

    tissue_mask = None
    if args.tissue_mask:
        tissue_mask = get_tissue_mask(image, downscale=args.tissue_downscale, g_thresh=args.g_thresh)
        print(f"Tissue mask: {tissue_mask.mean():.3f} tissue fraction "
              f"(thumbnail {tissue_mask.shape}, downscale {args.tissue_downscale})")
        qc_dir = os.path.join(os.path.dirname(os.path.abspath(output_path)), 'qc')
        base_name = os.path.splitext(os.path.basename(input_path))[0]
        save_qc_mask(image, tissue_mask, args.tissue_downscale, qc_dir, base_name)

    print(f"Tiling with tile_size={tile_size}, overlap={overlap}")
    # Only tile coordinates are held; each tile is cut from `image` on demand in
    # the batch loop below, so we never keep a second copy of the whole slide.
    tiles = tile_wsi(
        image, tile_size, overlap,
        tissue_mask=tissue_mask,
        tissue_downscale=args.tissue_downscale,
        tissue_threshold=args.tissue_threshold,
    )
    print(f"Number of tiles: {len(tiles)}")
    gc.collect()

    h, w = grid_h, grid_w
    ol = int(round(tile_size * overlap))

    # Partition-of-unity blending accumulates directly into a uint8 buffer: the
    # window weights sum to exactly 1 at every covered pixel, so each pixel's
    # running total (a sum of non-negative pred*window contributions) climbs
    # monotonically to a final value <= 255 and can never overflow uint8. This
    # halves the accumulator vs float16 and removes the float->uint8 pass. Buffer
    # is grid-sized; cropped back to the original dimensions on save. Channel-
    # first (C, H, W) so each channel is contiguous and can be saved without a
    # copy -- an (H, W, C) layout forced a full second copy at save time.
    stitched = np.zeros((n_channels, h, w), dtype=np.uint8)

    batch_size = args.batch_size
    num_tiles = len(tiles)
    executor = ThreadPoolExecutor()
    for batch_start in tqdm(range(0, num_tiles, batch_size), desc="Running model inference on tiles"):
        batch_coords = tiles[batch_start:batch_start + batch_size]
        # Cut this batch's tiles from the slide on demand (only batch_size tiles
        # exist at once) instead of holding every tile for the whole slide.
        process_args = [
            (cut_tile(image, x, y, tile_size), x, y, config,
             infer_H_VECTOR_OD, infer_E_VECTOR_OD, training_H_VECTOR_OD, training_E_VECTOR_OD, transform)
            for (x, y) in batch_coords
        ]
        batch_results = list(executor.map(process_tile, process_args))
        tile_tensors = []
        tile_coords = []
        for tile_tensor, (x, y) in batch_results:
            tile_tensors.append(tile_tensor)
            tile_coords.append((x, y))
        batch = torch.stack(tile_tensors).to(device)
        with torch.no_grad():
            preds = model(batch)
            preds = preds.cpu().numpy()  # (B, ckpt_out_channels, H, W)
        if select_idx is not None:
            preds = preds[:, select_idx]  # keep only the channels we want to save
        for i in range(preds.shape[0]):
            pred = preds[i]  # (C, H, W), matches stitched's layout
            pred = (pred + 1) / 2
            pred = np.clip(pred * 255, 0, 255).astype(np.uint8)
            x, y = tile_coords[i]
            if blend:
                win2d = make_window(tile_size, ol, x, y, w, h)[:, :, 0]  # (H, W)
                # Floor each contribution to uint8 (astype truncates); the sum of
                # floors is <= the true weighted sum <= 255, so the uint8 += below
                # is guaranteed not to wrap. See the accumulator note above.
                contrib = (pred.astype(np.float32) * win2d).astype(np.uint8)
                stitched[:, y:y+tile_size, x:x+tile_size] += contrib
            else:
                stitched[:, y:y+tile_size, x:x+tile_size] = pred
    executor.shutdown(wait=True)

    del tiles, image  # slide no longer needed once every tile has been cut
    gc.collect()
    torch.cuda.empty_cache()

    print("Saving...")
    # stitched is already the finished (C, H, W) uint8 image (partition-of-unity
    # blend accumulated in place). The grid padding is cropped off by the writer
    # (lazily in vips / via a view for tifffile), so no copy of the stack is made.
    base = os.path.splitext(output_path)[0]
    if base.endswith('.ome'):
        base = base[:-len('.ome')]  # so we don't produce test.ome.ome.tiff

    if args.format == 'ome':
        ome_path = f"{base}.ome.tiff"
        save_ome_tiff(stitched, ome_path, physical_size=out_mpp, out_hw=(orig_h, orig_w))
    else:
        # Single uncompressed multi-channel TIFF, (C, H, W) so readers see the
        # channel axis. tifffile writes contiguous full-resolution pages.
        tif_path = f"{base}.tif"
        print(f"Writing multi-channel TIFF ({n_channels} channels) to: {tif_path}")
        tifffile.imwrite(tif_path, stitched[:, :orig_h, :orig_w], bigtiff=True,
                         tile=(tile_size, tile_size),
                         photometric='minisblack', metadata={'axes': 'CYX'})
    del stitched
    gc.collect()
    return True


def main():
    parser = argparse.ArgumentParser(description="Tile and stitch WSI images.")
    parser.add_argument('input', type=str, help='Input WSI file, or a folder of WSIs')
    parser.add_argument('output', type=str, help='Output stitched TIFF file (single-slide input) or output folder (folder input)')
    parser.add_argument('--overlap', type=float, default=0.2, help='Overlap fraction (0-1), default 0.2')
    parser.add_argument('--model', type=str, default=None, help='Path to model checkpoint (.pth). If not set, uses config.CHECKPOINT_PATH or best_pix2pix_checkpoint.pth in config dir.')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for inference (default: 16)')
    parser.add_argument('--blend', default=True, help='Enable partition-of-unity blending of overlapping tiles (default: True)')
    parser.add_argument('--level', type=int, default=0, help='Pyramid level for pyvips openslideload when reading .ndpi/.svs files (default: 0)')
    parser.add_argument('--target_mpp', type=float, default=0.5, help='Target microns-per-pixel the model was trained at (default: 0.5). Each slide is downscaled by an integer factor (from its own metadata mpp) to get closest to this.')
    parser.add_argument('--overwrite', action='store_true', help='Re-run slides whose output already exists (folder mode). By default existing outputs are skipped.')
    parser.add_argument('--format', choices=['ome', 'tif'], default='ome', help="Output format: 'ome' for a QuPath-ready OME-TIFF, 'tif' for a single multi-channel TIFF (default: ome)")
    parser.add_argument('--physical_size', type=float, default=0.4416, help='Fallback physical pixel size in microns for OME metadata when a slide has no mpp (default: 0.4416)')
    parser.add_argument('--tissue_mask', action='store_true', default=True, help='Skip background tiles using a tissue mask (default: on)')
    parser.add_argument('--no_tissue_mask', dest='tissue_mask', action='store_false', help='Run the model on every tile, including background')
    parser.add_argument('--tissue_downscale', type=int, default=8, help='Downscale factor for the tissue-mask thumbnail (default: 8)')
    parser.add_argument('--g_thresh', type=int, default=170, help='Green-channel threshold for tissue detection; pixels below this are tissue (default: 170)')
    parser.add_argument('--tissue_threshold', type=float, default=0.05, help='Minimum tissue fraction to keep a tile (default: 0.05)')
    parser.add_argument('--memory_fraction', type=float, default=MEMORY_SAFETY_FRACTION,
                        help=f'Fraction of currently-available RAM the peak estimate must fit under '
                             f'(default: {MEMORY_SAFETY_FRACTION}). Raise toward 1.0 to attempt slides that '
                             f'narrowly exceed the budget; >1.0 allows relying on swap/page cache.')
    parser.add_argument('--no_crop', action='store_true',
                        help='Skip slides that exceed the RAM budget instead of cropping them to fit.')
    parser.add_argument('--no_memory_check', action='store_true',
                        help='Skip the pre-flight RAM check entirely and attempt every slide. '
                             'Risks the OOM killer terminating the process on very large slides.')
    parser.add_argument('--reverse', action='store_true',
                        help='Process slides in reverse name order (folder mode), e.g. to run a second machine from the other end.')
    args = parser.parse_args()

    # Output extension per format; keeps folder-mode job names consistent.
    out_ext = '.ome.tiff' if args.format == 'ome' else '.tif'

    # Build the list of (input_path, output_path) jobs.
    if os.path.isdir(args.input):
        # gdc-client writes each slide into its own <file id>/ folder, so search recursively
        slides = sorted(
            (p for p in Path(args.input).rglob('*') if p.name.lower().endswith(WSI_EXTENSIONS)),
            key=lambda p: p.name,
            reverse=args.reverse,
        )
        if not slides:
            print(f"No WSI files ({', '.join(WSI_EXTENSIONS)}) found in {args.input}")
            return
        os.makedirs(args.output, exist_ok=True)
        jobs = [
            (
                str(p),
                os.path.join(args.output, os.path.splitext(p.name)[0] + out_ext),
            )
            for p in slides
        ]
        print(f"Found {len(jobs)} WSI(s) in {args.input}")
    else:
        out_dir = os.path.dirname(args.output)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        jobs = [(args.input, args.output)]

    # Load model and set up transform once, shared across all slides.
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    checkpoint_path = args.model or str(cfg.REPO / config.CHECKPOINT_PATH)
    model, ckpt_out_channels = load_model(checkpoint_path, device)

    # Decide which of the model's output channels to actually save. When the
    # checkpoint emits more channels than we want (config.CHANNELS_TO_PREDICT is
    # a subset), select those indices from each prediction; otherwise keep all.
    channels_to_predict = list(getattr(config, 'CHANNELS_TO_PREDICT', []) or [])
    if channels_to_predict and len(channels_to_predict) != ckpt_out_channels:
        if max(channels_to_predict) >= ckpt_out_channels:
            raise ValueError(
                f"config.CHANNELS_TO_PREDICT references channel {max(channels_to_predict)} "
                f"but the checkpoint only outputs {ckpt_out_channels} channels.")
        select_idx = channels_to_predict
        print(f"Model outputs {ckpt_out_channels} channels; saving subset of "
              f"{len(select_idx)}: {select_idx}")
    else:
        select_idx = None  # keep every output channel, in order
        print(f"Model outputs {ckpt_out_channels} channels; saving all.")

    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    training_H_VECTOR_OD = np.array(config.TRAINING_H_VECTOR_OD)
    training_E_VECTOR_OD = np.array(config.TRAINING_E_VECTOR_OD)
    infer_H_VECTOR_OD = np.array(config.INFER_H_VECTOR_OD)
    infer_E_VECTOR_OD = np.array(config.INFER_E_VECTOR_OD)

    n_done = n_skipped = n_error = 0
    for idx, (input_path, output_path) in enumerate(jobs, 1):
        print(f"\n=== [{idx}/{len(jobs)}] {os.path.basename(input_path)} ===")
        if not args.overwrite and os.path.exists(output_path):
            print(f"Output already exists, skipping: {output_path}")
            n_skipped += 1
            continue
        try:
            ok = process_slide(
                input_path, output_path, args, model, device, transform,
                training_H_VECTOR_OD, training_E_VECTOR_OD,
                infer_H_VECTOR_OD, infer_E_VECTOR_OD,
                select_idx=select_idx,
            )
            if ok:
                n_done += 1
            else:
                n_skipped += 1
        except MemoryError:
            # Estimate undershot the real peak; recover and keep the batch alive.
            print(f"OUT OF MEMORY on {input_path}: skipping and continuing.")
            n_skipped += 1
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"ERROR processing {input_path}: {e}")
            n_error += 1
            gc.collect()
            torch.cuda.empty_cache()

    print(f"\nDone. processed={n_done}, skipped={n_skipped}, errored={n_error}, total={len(jobs)}")
    for rows, name, header, what in [
        (SKIPPED, 'inference_skipped.csv', 'slide,estimated_peak_GB,budget_GB', 'skipped'),
        (CROPPED, 'inference_cropped.csv',
         'slide,crop_left_px,crop_top_px,crop_width_px,crop_height_px,pct_tissue_kept,'
         'full_slide_peak_GB,cropped_peak_GB,budget_GB', 'cropped'),
    ]:
        if rows and os.path.isdir(args.output):
            log = os.path.join(args.output, name)
            with open(log, 'a') as f:
                if f.tell() == 0:
                    f.write(header + '\n')
                f.writelines(','.join(map(str, r)) + '\n' for r in rows)
            print(f"{len(rows)} slides {what} by the memory check -> {log}")


if __name__ == "__main__":
    main()
