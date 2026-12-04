from scipy.ndimage import distance_transform_edt
from skimage.segmentation import watershed
from skimage.measure import regionprops, label
import numpy as np
import pandas as pd

def dilate_nuclei(labels, expand_radius=10):
    """
    Expand labeled nuclei by a fixed distance using watershed-based expansion.
    Preserves original nucleus IDs and prevents overlaps.
    """
    if labels.ndim != 2:
        raise ValueError("Input `labels` must be a 2D label image.")
    
    labels = labels.astype(np.int32)
    
    # Create binary mask of nuclei
    nuclei_mask = labels > 0
    
    # Distance from nearest nucleus pixel for background
    dist_from_nuclei = distance_transform_edt(~nuclei_mask)
    
    # Restrict possible growth area to expand_radius
    grow_zone = dist_from_nuclei <= expand_radius
    
    # For watershed, we need distance transform from EACH labeled region
    # Use the negative distance from nuclei so watershed flows outward
    expanded_labels = watershed(
        dist_from_nuclei,  # Use positive distance (watershed assigns to nearest seed)
        markers=labels,
        mask=grow_zone
    ).astype(labels.dtype)

    expanded_labels[labels > 0] = 0
    
    return expanded_labels

def mean_intensity_masks(region_labels, images_dict):
    """
    For a labeled region map and a dict of images (per model),
    compute semantic masks where each labeled object is filled
    with its mean intensity from the image. Also return the per-object dicts.

    Parameters
    ----------
    region_labels : (H,W) int array
        0 = background, 1..N = object ids
    images_dict : dict[str, np.ndarray]
        {model_name: (H,W) image}

    Returns
    -------
    masks : dict[str, np.ndarray]
        {model_name: (H,W) float/np.ndarray} mean-filled mask per model
    dicts : dict[str, dict[int,float]]
        {model_name: {label_id: mean_intensity}}
    """
    masks = {}
    dicts = {}
    for model_name, im in images_dict.items():
        mask_im, intensity_dict = get_mean_intensity_per_object(region_labels, im)
        masks[model_name] = mask_im
        dicts[model_name] = intensity_dict
    return masks, dicts


def get_mean_intensity_per_object(obj_mask, IF_im):
    """
    Takes a semantic segmentation mask of nuclei/cytoplasm and returns a mask where it replaced
    each nucleus/cytoplasm region with its mean intensity from the IF_im. 
    Also returns a dictionary with object id as key and mean intensity as value, excluding object id 0 (background).
    """
    IF_im = IF_im.squeeze()

    # Prepare output image
    mean_intensity_im = np.zeros_like(IF_im, dtype=np.float32)
    props = regionprops(obj_mask)

    mean_dict = {}

    for p in props:
        obj_id = p.label
        if obj_id == 0:
            continue
        coords = p.coords
        rr, cc = coords[:, 0], coords[:, 1]
        mean_val = np.mean(IF_im[rr, cc])
        mean_intensity_im[rr, cc] = mean_val
        mean_dict[obj_id] = mean_val

    # Clip and convert to uint8
    mean_intensity_im = np.clip(mean_intensity_im, 0, 255).astype(np.uint8)

    return mean_intensity_im, mean_dict

def mean_intensity_masks(region_labels, images_dict):
    """
    For a labeled region map and a dict of images (per model),
    compute semantic masks where each labeled object is filled
    with its mean intensity from the image. Also return the per-object dicts.

    Parameters
    ----------
    region_labels : (H,W) int array
        0 = background, 1..N = object ids
    images_dict : dict[str, np.ndarray]
        {model_name: (H,W) image}

    Returns
    -------
    masks : dict[str, np.ndarray]
        {model_name: (H,W) float/np.ndarray} mean-filled mask per model
    dicts : dict[str, dict[int,float]]
        {model_name: {label_id: mean_intensity}}
    """
    masks = {}
    dicts = {}
    for model_name, im in images_dict.items():
        mask_im, intensity_dict = get_mean_intensity_per_object(region_labels, im)
        masks[model_name] = mask_im
        dicts[model_name] = intensity_dict
    return masks, dicts


def update_accumulators(per_model_dicts, tile_idx, marker, accum):
    """
    Update cross-tile accumulators with unique ids.
    per_model_dicts : {model_name: {label_id: value}}
    accum : {model_name: {marker: {unique_cell_id: value}}}
    """
    for model_name, d in per_model_dicts.items():
        mm = accum.setdefault(model_name, {})
        mm_marker = mm.setdefault(marker, {})
        for cell_id, val in d.items():
            uid = f"tile{tile_idx}_cell{cell_id}"
            mm_marker[uid] = val
