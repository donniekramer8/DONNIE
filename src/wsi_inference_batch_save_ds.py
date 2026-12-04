import os
import gc
import argparse
import glob
import numpy as np
import torch
import tifffile
from tqdm import tqdm
from torchvision import transforms as T
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

import config
from src.old_wsi_inferences.wsi_inference import read_npdi, tile_wsi, load_model, process_tile


def run_inference(input_path, output_path, overlap=0.2, model_checkpoint=None,
                  batch_size=16, blend=True, ndpi_layer=0, save_ds=1):
    tile_size = getattr(config, 'IMAGE_SIZE', 128)

    print(f"Reading image: {input_path}")
    input_lower = input_path.lower()
    if input_lower.endswith('.tif') or input_lower.endswith('.tiff'):
        image = tifffile.imread(input_path)
    elif input_lower.endswith('.ndpi'):
        image = read_npdi(input_path)
    else:
        image = np.array(Image.open(input_path))
    if image.shape[-1] == 4:
        image = image[..., :3]
    print(f"Image shape: {image.shape}")

    tiles = tile_wsi(image, tile_size, overlap)
    print(f"Number of tiles: {len(tiles)}")
    imshape = image.shape
    del image

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    checkpoint_path = model_checkpoint
    if checkpoint_path is None:
        checkpoint_path = getattr(config, 'CHECKPOINT_PATH', None)
    if checkpoint_path is None:
        checkpoint_path = os.path.join(config.CHECKPOINT_DIR, 'best_pix2pix_checkpoint.pth')
    model = load_model(checkpoint_path, device)
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    training_H_VECTOR_OD = np.array(config.TRAINING_H_VECTOR_OD)
    training_E_VECTOR_OD = np.array(config.TRAINING_E_VECTOR_OD)
    infer_H_VECTOR_OD = np.array(config.INFER_H_VECTOR_OD)
    infer_E_VECTOR_OD = np.array(config.INFER_E_VECTOR_OD)

    h, w = imshape[:2]
    n_channels = config.N_CHANNELS

    if blend:
        ol = int(round(tile_size * overlap))
        r = np.linspace(1 / (ol + 1), 1, ol, dtype=np.float16)
        w1d = np.ones(tile_size, dtype=np.float16)
        w1d[:ol] = r
        w1d[-ol:] = r[::-1]
        win2d = np.outer(w1d, w1d).astype(np.float16)[..., None]
        stitched = np.zeros((h, w, n_channels), dtype=np.float16)
        weight = np.zeros((h, w, 1), dtype=np.float16)
    else:
        stitched = np.zeros((h, w, n_channels), dtype=np.uint8)

    num_tiles = len(tiles)
    for batch_start in tqdm(range(0, num_tiles, batch_size), desc="Running model inference on tiles"):
        batch_tiles = tiles[batch_start:batch_start + batch_size]
        process_args = [
            (tile, x, y, config, infer_H_VECTOR_OD, infer_E_VECTOR_OD, training_H_VECTOR_OD, training_E_VECTOR_OD, transform)
            for tile, (x, y) in batch_tiles
        ]
        with ThreadPoolExecutor() as executor:
            batch_results = list(executor.map(process_tile, process_args))
        tile_tensors = []
        tile_coords = []
        for tile_tensor, (x, y) in batch_results:
            tile_tensors.append(tile_tensor)
            tile_coords.append((x, y))
        batch = torch.stack(tile_tensors).to(device)
        with torch.no_grad():
            preds = model(batch)
            preds = preds.cpu().numpy()
        for i in range(preds.shape[0]):
            pred = preds[i]
            pred = np.transpose(pred, (1, 2, 0))
            pred = (pred + 1) / 2
            pred = np.clip(pred * 255, 0, 255).astype(np.uint8)
            x, y = tile_coords[i]
            if blend:
                pred_f = pred.astype(np.float16) * win2d
                stitched[y:y+tile_size, x:x+tile_size] += pred_f
                weight[y:y+tile_size, x:x+tile_size] += win2d
            else:
                stitched[y:y+tile_size, x:x+tile_size] = pred

    del tiles
    gc.collect()
    torch.cuda.empty_cache()

    print("Normalizing and saving...")
    if blend:
        block_size = 2048
        for by in range(0, h, block_size):
            for bx in range(0, w, block_size):
                by_end = min(by + block_size, h)
                bx_end = min(bx + block_size, w)
                block_s = stitched[by:by_end, bx:bx_end]
                block_w = weight[by:by_end, bx:bx_end]
                block_s /= np.clip(block_w, 1e-6, None)
                block_s[...] = np.clip(block_s, 0, 255).astype(np.uint8)
        del weight
        result = stitched.astype(np.uint8)
        del stitched
        gc.collect()
    else:
        result = stitched

    if save_ds and save_ds > 1:
        result = result[::save_ds, ::save_ds]

    print(f"Saving stitched image to: {output_path}")
    tifffile.imwrite(output_path, result, bigtiff=True)


def main():
    parser = argparse.ArgumentParser(description="Batch process NDPI files in a directory using pix2pix inference.")
    parser.add_argument('input_dir', type=str, help='Directory containing input NDPI files')
    parser.add_argument('output_dir', type=str, help='Directory to save output stitched TIFF files')
    parser.add_argument('--overlap', type=float, default=0.2, help='Overlap fraction (0-1), default 0.2')
    parser.add_argument('--model', type=str, default=None, help='Path to model checkpoint (.pth). If not set, uses config.CHECKPOINT_PATH.')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for inference (default: 16)')

    def str2bool(v):
        if isinstance(v, bool):
            return v
        if v.lower() in ('yes', 'true', 't', 'y', '1'):
            return True
        elif v.lower() in ('no', 'false', 'f', 'n', '0'):
            return False
        else:
            raise argparse.ArgumentTypeError('Boolean value expected.')

    parser.add_argument('--blend', type=str2bool, nargs='?', const=True, default=True, help='Enable blending of overlapping tiles (default: True)')
    parser.add_argument('--ndpi_layer', type=int, default=0, help='Layer index to read from NDPI files (default: 0)')
    parser.add_argument('--ome_tiff', type=str2bool, nargs='?', const=True, default=False, help='Save output as OME-TIFF format, (True / False), default False')
    parser.add_argument('--save_ds', type=int, default=16, help='Downsample factor for saved output images (skip pixels), default 16')

    args = parser.parse_args()

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
        print(f"Created output directory: {args.output_dir}")

    ndpi_files = glob.glob(os.path.join(args.input_dir, "*.ndpi"))

    if not ndpi_files:
        print(f"No .ndpi files found in {args.input_dir}")
        return

    print(f"Found {len(ndpi_files)} .ndpi files. Starting batch processing...")

    for ndpi_path in ndpi_files:
        filename = os.path.basename(ndpi_path)
        if args.ome_tiff:
            out_filename = os.path.splitext(filename)[0] + ".ome.tif"
        else:
            out_filename = os.path.splitext(filename)[0] + ".tif"

        output_path = os.path.join(args.output_dir, out_filename)

        print(f"\nProcessing: {filename}")
        try:
            run_inference(
                input_path=ndpi_path,
                output_path=output_path,
                overlap=args.overlap,
                model_checkpoint=args.model,
                batch_size=args.batch_size,
                blend=args.blend,
                ndpi_layer=args.ndpi_layer,
                save_ds=args.save_ds
            )
            print(f"Finished processing: {filename}")
        except Exception as e:
            print(f"Error processing {filename}: {e}")

if __name__ == "__main__":
    main()
    # python src/wsi_inference_batch_save_ds.py <SLIDE_DIR> <OUTPUT_DIR> \
    #     --overlap 0.2 --batch_size 32 --ndpi_layer 0 --save_ds 16 --blend False
