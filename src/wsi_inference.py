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
import time
from concurrent.futures import ThreadPoolExecutor

import pyvips

def read_npdi(pth, level=0):
    img = pyvips.Image.openslideload(pth, level=level)

    # Ensure 8-bit RGB(A)
    if img.format != "uchar":
        img = img.cast("uchar")
    if img.bands not in (3, 4):
        img = img.colourspace("srgb")

    # Materialize in RAM
    buf = img.write_to_memory()
    arr = np.ndarray(
        buffer=buf,
        dtype=np.uint8,
        shape=(img.height, img.width, img.bands),
    )

    return arr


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

    tiles = []
    for row, y in enumerate(ys):
        for col, x in enumerate(xs):
            if not keep[row, col]:
                continue
            y_end = min(y + tile_size, h)
            x_end = min(x + tile_size, w)
            tile = image[y:y_end, x:x_end]
            if tile.shape[0] != tile_size or tile.shape[1] != tile_size:
                pad_spec = [(0, tile_size - tile.shape[0]), (0, tile_size - tile.shape[1])]
                if image.ndim == 3:
                    pad_spec.append((0, 0))
                tile = np.pad(tile, pad_spec, mode='edge')
            else:
                tile = tile.copy()
            tiles.append((tile, (x, y)))
    if tissue_mask is not None:
        total = keep.size
        skipped = total - len(tiles)
        print(f"Tissue masking: kept {len(tiles)} tiles, skipped {skipped} background tiles "
              f"({100 * skipped / max(total, 1):.1f}% skipped)")
    return tiles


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
    r = np.linspace(0.0, 1.0, ol, dtype=np.float16)  # Bartlett ramp, sums to 1

    def axis_win(pos, extent):
        wl = np.ones(tile_size, dtype=np.float16)
        wl[:ol] = r            # ramp up on the leading edge
        wl[-ol:] = r[::-1]     # ramp down on the trailing edge
        if pos == 0:
            wl[:ol] = 1.0      # image border: no left/top neighbor
        if pos + tile_size >= extent:
            wl[-ol:] = 1.0     # image border: no right/bottom neighbor
        return wl

    wx = axis_win(x, w)
    wy = axis_win(y, h)
    return np.outer(wy, wx).astype(np.float16)[..., None]


def numpy_to_vips(arr):
    """Wrap a single-band uint8 numpy array (H, W) as a pyvips image without a copy."""
    h, w = arr.shape
    arr = np.ascontiguousarray(arr)
    return pyvips.Image.new_from_memory(arr.data, w, h, 1, "uchar")


def save_ome_tiff(channels, out_path, physical_size=0.4416):
    """
    Build an OME-TIFF C-stack directly from in-memory per-channel uint8 arrays.

    Mirrors ims2omecstack() from make_ome_tif_from_tif.ipynb: each channel is a
    single-band page, joined horizontally with page-height metadata + OME XML so
    readers (QuPath) interpret the strip as a C dimension. Avoids the per-channel
    TIFF round-trip to disk.
    """
    imobjs = [numpy_to_vips(c) for c in channels]
    zlen = len(imobjs)
    image_height, image_width = channels[0].shape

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

    print(f"Writing OME-TIFF ({zlen} channels) to: {out_path}")
    if image_width < 512 or image_height < 512:
        comp.tiffsave(out_path, compression='lzw', bigtiff=True)
    else:
        comp.tiffsave(out_path, compression='lzw', tile=True,
                      tile_width=512, tile_height=512,
                      pyramid=True, subifd=True, bigtiff=True)


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    gen_encoder = checkpoint['generator_encoder']
    # Output channel count comes from the checkpoint itself, so 30-channel and subset models both load
    # regardless of config.N_CHANNELS.
    n_out = checkpoint['generator_state_dict']['final.weight'].shape[0]
    if gen_encoder == 'convnext_tiny':
        model = Pix2PixGenerator_convnext_tiny(out_channels=n_out)
    elif gen_encoder == 'convnext_base':
        model = Pix2PixGenerator_convnext_base(out_channels=n_out)
    elif gen_encoder == 'convnext_large':
        model = Pix2PixGenerator_convnext_large(out_channels=n_out)
    elif gen_encoder == 'UNet_no_convnext':
        model = UNetGenerator256(out_channels=n_out)
    else:
        raise ValueError(f"Unknown GENERATOR_MODEL: {gen_encoder}. Supported: 'convnext_tiny', 'convnext_base', 'convnext_large', 'UNet_no_convnext'.")
    model.load_state_dict(checkpoint['generator_state_dict'])
    model.to(device)
    model.eval()
    return model


def process_tile(args):
    tile, x, y, config, INFER_H_VECTOR_OD, INFER_E_VECTOR_OD, TRAINING_H_VECTOR_OD, TRAINING_E_VECTOR_OD, transform = args
    tile_img = Image.fromarray(tile.astype(np.uint8))
    if config.MACENKO:
        # TODO: save this as a variable in model maybe? checkpoint['macenko']
        tile_img = get_mackeno_normHE(tile_img, INFER_H_VECTOR_OD, INFER_E_VECTOR_OD, TRAINING_H_VECTOR_OD, TRAINING_E_VECTOR_OD)
    tile_tensor = transform(tile_img)
    return tile_tensor, (x, y)


def predict_image(models, image, tile_size, overlap, batch_size=32, tissue_mask=None,
                  tissue_downscale=8, tissue_threshold=0.05, device=None):
    """
    Tiles an in-memory H&E RGB image, runs every model in `models` on each batch of tiles, and
    stitches the predictions with the partition-of-unity blend.

    Tiling and H&E preprocessing are done once and shared by all models, so evaluating many
    checkpoints on the same image costs one tiling pass. Returns a list (one per model) of
    uint8 (H, W, C) arrays cropped to the original image size.
    """
    if device is None:
        device = next(models[0].parameters()).device
    orig_h, orig_w = image.shape[:2]
    # Tile onto a regular grid so the blend window is a partition of unity (no
    # per-image weight buffer / normalization pass needed). Grid cells past the
    # image edge are padded per-tile, so no full-size padded copy is made.
    grid_h, grid_w = grid_shape(orig_h, orig_w, tile_size, overlap)
    tiles = tile_wsi(
        image, tile_size, overlap,
        tissue_mask=tissue_mask,
        tissue_downscale=tissue_downscale,
        tissue_threshold=tissue_threshold,
    )
    print(f"Number of tiles: {len(tiles)}")

    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    training_H_VECTOR_OD = np.array(config.TRAINING_H_VECTOR_OD)
    training_E_VECTOR_OD = np.array(config.TRAINING_E_VECTOR_OD)
    infer_H_VECTOR_OD = np.array(config.INFER_H_VECTOR_OD)
    infer_E_VECTOR_OD = np.array(config.INFER_E_VECTOR_OD)

    h, w = grid_h, grid_w
    ol = int(round(tile_size * overlap))

    # Partition-of-unity blending: window weights sum to 1 at every pixel, so
    # accumulating pred*window directly yields the final image with no weight
    # buffer and no normalization pass. Buffer is grid-sized; cropped on return.
    stitched = [np.zeros((h, w, m.final.out_channels), dtype=np.float16) for m in models]

    num_tiles = len(tiles)
    executor = ThreadPoolExecutor()
    for batch_start in tqdm(range(0, num_tiles, batch_size), desc="Running model inference on tiles"):
        batch_tiles = tiles[batch_start:batch_start + batch_size]
        process_args = [
            (tile, x, y, config, infer_H_VECTOR_OD, infer_E_VECTOR_OD, training_H_VECTOR_OD, training_E_VECTOR_OD, transform)
            for tile, (x, y) in batch_tiles
        ]
        batch_results = list(executor.map(process_tile, process_args))
        tile_tensors = []
        tile_coords = []
        for tile_tensor, (x, y) in batch_results:
            tile_tensors.append(tile_tensor)
            tile_coords.append((x, y))
        batch = torch.stack(tile_tensors).to(device)
        windows = [make_window(tile_size, ol, x, y, w, h) for x, y in tile_coords]
        for model, buf in zip(models, stitched):
            with torch.no_grad():
                preds = model(batch)
                preds = preds.cpu().numpy()  # (B, C, H, W)
            for i in range(preds.shape[0]):
                pred = preds[i]
                pred = np.transpose(pred, (1, 2, 0))  # (H, W, C)
                pred = (pred + 1) / 2
                pred = np.clip(pred * 255, 0, 255).astype(np.uint8)
                x, y = tile_coords[i]
                pred_f = pred.astype(np.float16) * windows[i]
                buf[y:y+tile_size, x:x+tile_size] += pred_f
    executor.shutdown(wait=True)
    del tiles

    # Partition-of-unity accumulation is already normalized; just clip, cast,
    # and crop the grid padding back to the original dimensions, block by block
    # to avoid a full-size float32 copy.
    block_size = 2048
    outputs = []
    for buf in stitched:
        out = np.empty((orig_h, orig_w, buf.shape[2]), dtype=np.uint8)
        for by in range(0, orig_h, block_size):
            for bx in range(0, orig_w, block_size):
                by_end = min(by + block_size, orig_h)
                bx_end = min(bx + block_size, orig_w)
                block_s = buf[by:by_end, bx:bx_end].astype(np.float32, copy=True)
                np.clip(block_s, 0, 255, out=block_s)
                out[by:by_end, bx:bx_end] = block_s.astype(np.uint8)
        outputs.append(out)
    del stitched
    gc.collect()
    return outputs


def main():
    parser = argparse.ArgumentParser(description="Tile and stitch WSI images.")
    parser.add_argument('input', type=str, help='Input WSI TIFF file')
    parser.add_argument('output', type=str, help='Output stitched TIFF file')
    parser.add_argument('--overlap', type=float, default=0.2, help='Overlap fraction (0-1), default 0.2')
    parser.add_argument('--model', type=str, default=None, help='Path to model checkpoint (.pth). If not set, uses config.CHECKPOINT_PATH or best_pix2pix_checkpoint.pth in config dir.')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for inference (default: 16)')
    parser.add_argument('--level', type=int, default=0, help='Pyramid level for pyvips openslideload when reading .ndpi/.svs files (default: 0)')
    parser.add_argument('--format', choices=['ome', 'tif'], default='ome', help="Output format: 'ome' for a QuPath-ready OME-TIFF, 'tif' for a single uncompressed multi-channel TIFF (default: ome)")
    parser.add_argument('--physical_size', type=float, default=0.4416, help='Physical pixel size in microns for OME metadata (default: 0.4416)')
    parser.add_argument('--tissue_mask', action='store_true', default=True, help='Skip background tiles using a tissue mask (default: on)')
    parser.add_argument('--no_tissue_mask', dest='tissue_mask', action='store_false', help='Run the model on every tile, including background')
    parser.add_argument('--tissue_downscale', type=int, default=8, help='Downscale factor for the tissue-mask thumbnail (default: 8)')
    parser.add_argument('--g_thresh', type=int, default=170, help='Green-channel threshold for tissue detection; pixels below this are tissue (default: 170)')
    parser.add_argument('--tissue_threshold', type=float, default=0.05, help='Minimum tissue fraction to keep a tile (default: 0.05)')
    args = parser.parse_args()

    tile_size = getattr(config, 'IMAGE_SIZE', 128)
    overlap = args.overlap
    print(f"Reading image: {args.input}")
    input_lower = args.input.lower()
    if input_lower.endswith('.tif') or input_lower.endswith('.tiff'):
        image = tifffile.imread(args.input)
    elif input_lower.endswith('.ndpi') or input_lower.endswith('.svs'):
        image = read_npdi(args.input, level=args.level)
    else:
        image = np.array(Image.open(args.input))
    if image.shape[-1] == 4:
        image = image[..., :3]  # Drop alpha
    print(f"Image shape: {image.shape}")
    orig_h, orig_w = image.shape[:2]
    grid_h, grid_w = grid_shape(orig_h, orig_w, tile_size, overlap)
    print(f"Grid shape: {grid_h}x{grid_w} (orig {orig_h}x{orig_w})")
    print(f"Tiling with tile_size={tile_size}, overlap={overlap}")

    tissue_mask = None
    if args.tissue_mask:
        tissue_mask = get_tissue_mask(image, downscale=args.tissue_downscale, g_thresh=args.g_thresh)
        print(f"Tissue mask: {tissue_mask.mean():.3f} tissue fraction "
              f"(thumbnail {tissue_mask.shape}, downscale {args.tissue_downscale})")
        qc_dir = os.path.join(os.path.dirname(os.path.abspath(args.output)), 'qc')
        base_name = os.path.splitext(os.path.basename(args.input))[0]
        save_qc_mask(image, tissue_mask, args.tissue_downscale, qc_dir, base_name)

    # Load model. --model takes precedence (previously it was parsed but ignored, so
    # config.CHECKPOINT_PATH was always used).
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    checkpoint_path = args.model or getattr(config, 'CHECKPOINT_PATH', None)
    if checkpoint_path is None:
        checkpoint_path = os.path.join(config.CHECKPOINT_DIR, 'best_pix2pix_checkpoint.pth')
    print(f"Loading checkpoint: {checkpoint_path}")
    model = load_model(checkpoint_path, device)

    pred = predict_image(
        [model], image, tile_size, overlap,
        batch_size=args.batch_size,
        tissue_mask=tissue_mask,
        tissue_downscale=args.tissue_downscale,
        tissue_threshold=args.tissue_threshold,
        device=device,
    )[0]
    del image
    torch.cuda.empty_cache()

    print("Saving...")
    base = os.path.splitext(args.output)[0]
    if base.endswith('.ome'):
        base = base[:-len('.ome')]  # so we don't produce test.ome.ome.tiff
    n_channels = pred.shape[2]
    channels = [np.ascontiguousarray(pred[..., c]) for c in range(n_channels)]
    del pred
    gc.collect()

    if args.format == 'ome':
        ome_path = f"{base}.ome.tiff"
        save_ome_tiff(channels, ome_path, physical_size=args.physical_size)
    else:
        # Single uncompressed multi-channel TIFF, (C, H, W) so readers see the
        # channel axis. tifffile writes contiguous full-resolution pages.
        tif_path = f"{base}.tif"
        stack = np.stack(channels, axis=0)
        print(f"Writing multi-channel TIFF ({n_channels} channels) to: {tif_path}")
        tifffile.imwrite(tif_path, stack, bigtiff=True, tile=(tile_size, tile_size))
    del channels
    gc.collect()

if __name__ == "__main__":
    main()

    # python src/wsi_inference.py my_slide.ndpi predictions/my_slide.ome.tiff \
    #     --model checkpoints/sep-22_pwu_all_codex.pth --overlap 0.2 --batch_size 32
