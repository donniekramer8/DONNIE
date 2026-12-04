import numpy as np
from PIL import Image

# H, E stain OD vectors (from Ruifrok and Johnston, 2001)
H_VECTOR_OD = np.array([0.650, 0.704, 0.286])
E_VECTOR_OD = np.array([0.072, 0.990, 0.105])

def get_HE_channels(img, H_vector_OD, E_vector_OD):
    """
    Extract Hematoxylin and Eosin channels from an RGB image.
    
    Args:
        img: [h, w, 3] uint8 image (RGB in 0-255)
        H_vector_OD: length-3 OD vector (H)
        E_vector_OD: length-3 OD vector (E)
        
    Returns:
        hematoxylin_img: [h, w] float, H channel
        eosin_img: [h, w] float, E channel
    """
    
    h, w, _ = img.shape
    pixels = img.reshape(-1, 3)
    # Convert unique RGBs to OD (Ruifrok/Johnston convention)
    pixels_OD = -np.log((pixels.astype(np.float64) + 0.1) / 256.0)  # [n_unique, 3]
    
    # Normalize stain OD vectors
    H_vec = np.asarray(H_vector_OD, dtype=np.float64).flatten()
    H_vec = H_vec / np.linalg.norm(H_vec)
    E_vec = np.asarray(E_vector_OD, dtype=np.float64).flatten()
    E_vec = E_vec / np.linalg.norm(E_vec)
    R_vec = np.cross(H_vec, E_vec)
    R_vec = R_vec / np.linalg.norm(R_vec)
    
    # Stain matrix (columns are normalized OD vectors)
    M = np.stack([H_vec, E_vec, R_vec], axis=0)  # shape [3, 3]

    invM = np.linalg.inv(M)
    
    # Deconvolve unique ODs
    stains = pixels_OD @ invM  # [n_unique, 3]
    
    # Map stains back to original image shape
    stain_img = stains.reshape(h, w, 3)
    
    hematoxylin_img = stain_img[:, :, 0]
    eosin_img = stain_img[:, :, 1]
    # residual_img = stain_img[:, :, 2]
    return hematoxylin_img, eosin_img


def reconstruct_HE(hematoxylin_img, eosin_img, H_vector_OD, E_vector_OD, residual_img=None):
    """
    Reconstruct RGB H&E image from stain channels (H, E, optional residual).
    
    Args:
        hematoxylin_img: (h, w) array
        eosin_img: (h, w) array
        H_vector_OD: (3,) array-like, stain vector for H, OD space
        E_vector_OD: (3,) array-like, stain vector for E, OD space
        residual_img: optional (h, w) array, residual channel
        
    Returns:
        img_recon: (h, w, 3) uint8 RGB image
    """
    h, w = hematoxylin_img.shape
    
    # Set residual to zeros if not provided
    if residual_img is None:
        residual_img = np.zeros((h, w), dtype=hematoxylin_img.dtype)
    
    # Normalize OD vectors
    H_vec = np.asarray(H_vector_OD, dtype=np.float64).flatten()
    H_vec = H_vec / np.linalg.norm(H_vec)
    E_vec = np.asarray(E_vector_OD, dtype=np.float64).flatten()
    E_vec = E_vec / np.linalg.norm(E_vec)
    R_vec = np.cross(H_vec, E_vec)
    R_vec = R_vec / np.linalg.norm(R_vec)
    
    # Stain matrix, columns are OD vectors (3x3)
    M = np.stack([H_vec, E_vec, R_vec], axis=1)
    
    # Stack stain images, shape [h, w, 3]
    S = np.stack([hematoxylin_img, eosin_img, residual_img], axis=-1)
    S_flat = S.reshape(-1, 3)   # [N, 3]
    
    # Compute OD values per pixel [N, 3]
    OD_recon = S_flat @ M.T
    
    # Reconstruct RGB intensities, clamp to [0,255]
    I_recon = 256.0 * np.exp(-OD_recon)
    I_recon = np.clip(I_recon, 0, 255)
    
    img_recon = I_recon.reshape(h, w, 3).astype(np.uint8)
    return img_recon

def get_mackeno_normHE(img, H_vector_OD, E_vector_OD, output_H_vector_OD, output_E_vector_OD):
    """
    Get Macenko normalized H&E image.
    """
    img = np.array(img, dtype=np.uint8)
    hematoxylin_img, eosin_img = get_HE_channels(img, H_vector_OD, E_vector_OD)
    img_recon = reconstruct_HE(hematoxylin_img, eosin_img, output_H_vector_OD, output_E_vector_OD)
    img_recon = Image.fromarray(img_recon).convert('RGB')
    return img_recon



# Florin normalization
import numpy as np
import cv2
from scipy.spatial.distance import cdist
from scipy.io import loadmat
import h5py  # type: ignore
import os
import warnings

def rgb2od(rgb):
    """Convert RGB color space to Optical density"""
    return -np.log((rgb.astype(np.float32) + 1) / 256)

def od2rgb(od):
    """Convert Optical density to RGB color space"""
    return np.clip((np.exp(-od) * 256 - 1), 0, 255).astype(np.uint8)

def sph2cart(azimuth, elevation, radius):
    """Convert spherical coordinates to cartesian coordinates (MATLAB sph2cart equivalent)"""
    x = radius * np.cos(elevation) * np.cos(azimuth)
    y = radius * np.cos(elevation) * np.sin(azimuth)
    z = radius * np.sin(elevation)
    return x, y, z

def calculate_gpaeh_data(im_tile):
    """Calculate gpaeh_data from image following MATLAB cart2sph conversion"""
    # Convert to optical density
    imod = rgb2od(im_tile)
    
    # Extract channels
    x, y, z = imod[:, :, 0], imod[:, :, 1], imod[:, :, 2]
    
    # Convert cartesian to spherical coordinates (matching MATLAB cart2sph)
    # MATLAB cart2sph returns [azimuth, elevation, radius]
    r = np.sqrt(x**2 + y**2 + z**2)
    gaz = np.arctan2(y, x)  # azimuth
    gel = np.arcsin(np.clip(z / (r + 1e-10), -1, 1))  # elevation (clipped to avoid numerical issues)
    gr = r  # radius
    
    # Reshape to match MATLAB: gpaeh_data = [reshape(gaz, 1, n).', reshape(gel, 1, n).']
    n = gaz.size
    gpaeh_data = np.column_stack([gaz.reshape(-1), gel.reshape(-1)])
    
    return gpaeh_data, gr.reshape(-1)

def soft_prob(centroids, gpaeh_data, chunk_size=1000000):
    """Calculate soft probabilities - Python version of MATLAB softProb function"""
    warnings.filterwarnings('ignore')
    
    n_points = gpaeh_data.shape[0]
    n_centroids = centroids.shape[0]
    
    # Pre-allocate as TRANSPOSED matrix (centroids × pixels)
    soft_probabilities = np.zeros((n_centroids, n_points), dtype=np.float32)
    sigma = 0.04
    
    # Progress reporting for large datasets
    if n_points > 1000000:
        print(f'Processing {n_points} pixels in chunks of {chunk_size}...')
    
    for i in range(0, n_points, chunk_size):
        end_idx = min(i + chunk_size, n_points)
        chunk_data = gpaeh_data[i:end_idx, :]
        
        # Process this chunk - using cdist for efficiency (equivalent to pdist2)
        distances = cdist(chunk_data, centroids, metric='euclidean')
        softening_factors = np.exp(-distances**2 / (2 * sigma**2))
        
        # Normalize probabilities (equivalent to bsxfun(@rdivide, ...))
        row_sums = np.sum(softening_factors, axis=1, keepdims=True)
        chunk_probs = softening_factors / row_sums
        
        # Store as transposed: transpose the chunk and assign to columns
        soft_probabilities[:, i:end_idx] = chunk_probs.T
        
        # Progress for very large datasets
        if n_points > 5000000 and (i % (chunk_size * 100)) == 0:
            print(f' Processed {100 * end_idx / n_points:.1f}% of pixels')
    
    return soft_probabilities

def load_matlab_matrix(mat_path, variable_name):
    """
    Load a matrix from a MATLAB .mat file (handles both v7.3 and older formats)
    """
    try:
        # First try with h5py for v7.3 files
        try:
            with h5py.File(mat_path, 'r') as f:
                # Debug: print all available variables
                #print(f"Available variables in {mat_path}:")
                for key in f.keys():
                    #print(f"  - {key}: {type(f[key])}")
                    pass
                    if hasattr(f[key], 'shape'):
                        #print(f"    Shape: {f[key].shape}")
                        pass
                
                if variable_name not in f:
                    raise KeyError(f"Variable '{variable_name}' not found in {mat_path}")
                
                # Load the dataset
                dataset = f[variable_name]
                
                # Convert to numpy array
                if hasattr(dataset, 'value'):  # older h5py versions
                    data = dataset.value
                else:  # newer h5py versions
                    data = dataset[:]
                
                # Convert to numpy array and handle data types
                data = np.array(data)
                
                # h5py loads data transposed compared to MATLAB, so we transpose back
                if data.ndim == 2:
                    data = data.T
                    
                return data
                
        except (OSError, ValueError) as h5_error:
            # If h5py fails due to file format, try with scipy.io.loadmat for older format files
            print(f"h5py failed, trying scipy.io.loadmat: {str(h5_error)}")
            mat_data = loadmat(mat_path)
            
            # Debug: print all available variables
            for key in mat_data.keys():
                if not key.startswith('__'):
                    #print(f"  - {key}: {type(mat_data[key])}, shape: {mat_data[key].shape}")
                    pass
            
            if variable_name not in mat_data:
                raise KeyError(f"Variable '{variable_name}' not found in {mat_path}")
            return mat_data[variable_name]
            
    except Exception as e:
        print(f"Error loading {variable_name} from {mat_path}: {str(e)}")
        raise

def florin_normHE(im_tile,centroids_path,color_basis_target_path,chunk_size=1000000):
    im_tile = np.array(im_tile)
    gpaeh_data, gr = calculate_gpaeh_data(im_tile)
    centroids = load_matlab_matrix(centroids_path, 'sourceCentroids')
    
    # Calculate soft probabilities
    prob_mat = soft_prob(centroids, gpaeh_data, chunk_size)
    
    # Load colorBasisTarget from MATLAB .mat file
    color_basis_target = load_matlab_matrix(color_basis_target_path, 'colorBasisTarget')
    
    # Reconstruct image: normImg_data = colorBasisTarget * probMat
    norm_img_data = color_basis_target @ prob_mat
    
    # Add gr component to the third channel: normImg_data(3, :) = reshape(gr, 1, n)
    h, w = im_tile.shape[:2]
    n = h * w
    norm_img_data_extended = np.zeros((3, n))
    norm_img_data_extended[:norm_img_data.shape[0], :] = norm_img_data
    norm_img_data_extended[2, :] = gr.reshape(1, n)
        
    # Reshape each spherical coordinate back to image dimensions
    sph_t = norm_img_data_extended[0, :].reshape(h, w)  # azimuth (theta)
    sph_p = norm_img_data_extended[1, :].reshape(h, w)  # elevation (phi)
    sph_r = norm_img_data_extended[2, :].reshape(h, w)  # radius
    
    # Convert from spherical to cartesian coordinates (optical density)
    od_r, od_g, od_b = sph2cart(sph_t, sph_p, sph_r)
    
    # Convert from optical density to RGB (following MATLAB mapping exactly)
    rgb_r = od2rgb(od_r)  # rgbR = od2rgb(odR)
    rgb_g = od2rgb(od_g)  # rgbB = od2rgb(odG) - Note the mapping!
    rgb_b = od2rgb(od_b)  # rgbG = od2rgb(odB) - Note the mapping!
    
    norm_image = np.stack([rgb_r, rgb_g, rgb_b], axis=2)
    return norm_image

def get_TA_from_imHE(imHE, g_thresh=170, scale_factor=10, minPixels=5000):
    """
    Compute the TA mask from an H&E image.

    Parameters:
        imHE (np.ndarray): Input H&E image (H, W, 3).
        g_thresh (int): Threshold for green channel.
        scale_factor (int): Factor to downscale for processing.
        minPixels (int): Minimum area for objects (at original scale).

    Returns:
        TA (np.ndarray): Boolean mask of TA (H, W).
    """
    h, w = imHE.shape[:2]
    imHE_scaled = cv2.resize(imHE, (w//scale_factor, h//scale_factor))
    TA0_scaled = imHE_scaled[:, :, 1] > g_thresh  # Green channel
    minPixels_scaled = minPixels // (scale_factor**2)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(TA0_scaled.astype(np.uint8), connectivity=8)
    mask_scaled = np.zeros_like(TA0_scaled)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= minPixels_scaled:
            mask_scaled[labels == i] = True
    TA_scaled = ~mask_scaled
    TA = cv2.resize(TA_scaled.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    return TA