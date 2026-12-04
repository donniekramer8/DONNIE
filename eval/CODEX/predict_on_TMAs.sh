#!/bin/bash

repo_pth="$(cd "$(dirname "$0")/../.." && pwd)"   # repository root
tma_pth="<CODEX_ROOT>/testing_data/TMA_1667_individual_cores_aligned"
tma_HE_pth="$tma_pth/HE"

# --- Model selection: uncomment exactly ONE block ---
# The checkpoint and its output directory must always be changed together. Writing one model's
# predictions into the other's folder silently corrupts the ConvNeXt-vs-U-Net comparison.

# Main model (ConvNeXt generator) -- used for all primary CODEX results
model_pth="$repo_pth/checkpoints/sep-22_pwu_all_codex.pth"
outpth_pred_IF="$tma_pth/pix2pix_convnext"

# U-Net ablation -- consumed by eval/CODEX/6_compare_conv_to_unet_pix2pix.ipynb
# model_pth="$repo_pth/checkpoints/oct-20_UNET_CODEX_30ch.pth"
# outpth_pred_IF="$tma_pth/UNET_pix2pix_CODEX_30ch"

# Create output directory
mkdir -p "$outpth_pred_IF"

# Change to project directory
cd "$repo_pth"

# Loop through all files in the HE directory
for input_file in "$tma_HE_pth"/*; do
    # Skip if not a file
    if [ ! -f "$input_file" ]; then
        continue
    fi
    
    # Get the filename without path
    filename=$(basename "$input_file")
    
    # Create output filename (replace extension with _pred.tif)
    base="${filename%.*}"
    output_file="$outpth_pred_IF/${base}.tif"
    
    echo "================================================"
    echo "Processing: $filename"
    echo "Input: $input_file"
    echo "Output: $output_file"
    echo "================================================"
    
    # Run inference
    python src/wsi_inference.py "$input_file" "$output_file" \
        --model "$model_pth" \
        --overlap 0.2 \
        --batch_size 32
    
    echo "Completed: $filename"
    echo ""
done

echo "All files processed!"