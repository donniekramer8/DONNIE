from tifffile import imread
import cv2
import numpy as np
import matplotlib.pyplot as plt

def pad_to_shape(img, target_shape):
    pad_height = target_shape[0] - img.shape[0]
    pad_width = target_shape[1] - img.shape[1]
    # If image is grayscale, shape may be 2D; if color, shape is 3D
    if img.ndim == 2:
        pad_widths = ((0, pad_height), (0, pad_width))
    else:
        pad_widths = ((0, pad_height), (0, pad_width), (0, 0))
    return np.pad(img, pad_widths, mode='constant', constant_values=0)

SHRT_MAX = 32767

def read_npdi(pth):
    import pyvips
    img = pyvips.Image.openslideload(pth, level=0)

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

def align_images(ref_path, mov_path, matrix_values):
    # Read images
    if ref_path.endswith('.ndpi'):
        im_ref = read_npdi(ref_path)
    else:
        im_ref = imread(ref_path)
    im_mov = imread(mov_path)

    print(f"Reference image shape: {im_ref.shape}, dtype: {im_ref.dtype}")
    print(f"\nMoving image shape: {im_mov.shape}, dtype: {im_mov.dtype}")

    # Pad both images so they are the same size
    ref_shape = im_ref.shape
    mov_shape = im_mov.shape

    # Determine the maximum height and width
    max_height = max(ref_shape[0], mov_shape[0])
    max_width = max(ref_shape[1], mov_shape[1])

    # Pad both images
    im_ref_pad = pad_to_shape(im_ref, (max_height, max_width))
    im_mov_pad = pad_to_shape(im_mov, (max_height, max_width))

    affine_matrix = np.array([
        [matrix_values[0], matrix_values[1], matrix_values[2]],
        [matrix_values[3], matrix_values[4], matrix_values[5]]
    ])

    # If image is too large for OpenCV, use split-4 approach
    if max_height >= SHRT_MAX or max_width >= SHRT_MAX:
        from skimage.transform import warp, AffineTransform
        # Convert 2x3 affine matrix to 3x3 for skimage
        affine_matrix_full_3x3 = np.vstack([affine_matrix, [0, 0, 1]])
        tform = AffineTransform(matrix=affine_matrix_full_3x3)
        im_mov_transformed = warp(
            im_mov_pad,
            inverse_map=tform.inverse,
            output_shape=(max_height, max_width),
            order=1,  # bilinear interpolation
            mode='constant',
            cval=0,
            preserve_range=True
        ).astype(im_ref.dtype) #.astype(np.uint8)
    else:
        im_mov_transformed = cv2.warpAffine(
            im_mov_pad,
            affine_matrix,
            (max_width, max_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0) if im_mov_pad.ndim == 3 else 0
        )

    return im_ref_pad, im_mov_pad, im_mov_transformed, affine_matrix

def align_single_channel(im_ref, im_mov, channel_idx, matrix_values):
    # Pad both images so they are the same size
    im_mov = im_mov[..., channel_idx]
    ref_shape = im_ref.shape
    mov_shape = im_mov.shape

    # Determine the maximum height and width
    max_height = max(ref_shape[0], mov_shape[0])
    max_width = max(ref_shape[1], mov_shape[1])

    # Pad both images
    im_ref_pad = pad_to_shape(im_ref, (max_height, max_width))
    im_mov_pad = pad_to_shape(im_mov, (max_height, max_width))

    affine_matrix = np.array([
        [matrix_values[0], matrix_values[1], matrix_values[2]],
        [matrix_values[3], matrix_values[4], matrix_values[5]]
    ])

    # If image is too large for OpenCV, use split-4 approach
    if max_height >= SHRT_MAX or max_width >= SHRT_MAX:
        from skimage.transform import warp, AffineTransform
        # Convert 2x3 affine matrix to 3x3 for skimage
        affine_matrix_full_3x3 = np.vstack([affine_matrix, [0, 0, 1]])
        tform = AffineTransform(matrix=affine_matrix_full_3x3)
        im_mov_transformed = warp(
            im_mov_pad,
            inverse_map=tform.inverse,
            output_shape=(max_height, max_width),
            order=1,  # bilinear interpolation
            mode='constant',
            cval=0,
            preserve_range=True
        ).astype(im_ref.dtype) #.astype(np.uint8)
    else:
        im_mov_transformed = cv2.warpAffine(
            im_mov_pad,
            affine_matrix,
            (max_width, max_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0) if im_mov_pad.ndim == 3 else 0
        )

    return im_ref_pad, im_mov_pad, im_mov_transformed, affine_matrix

def align_single_channel2(im_ref, im_mov, matrix_values):
    # Pad both images so they are the same size
    ref_shape = im_ref.shape
    mov_shape = im_mov.shape

    # Determine the maximum height and width
    max_height = max(ref_shape[0], mov_shape[0])
    max_width = max(ref_shape[1], mov_shape[1])

    # Pad both images
    im_ref_pad = pad_to_shape(im_ref, (max_height, max_width))
    im_mov_pad = pad_to_shape(im_mov, (max_height, max_width))

    affine_matrix = np.array([
        [matrix_values[0], matrix_values[1], matrix_values[2]],
        [matrix_values[3], matrix_values[4], matrix_values[5]]
    ])

    # If image is too large for OpenCV, use split-4 approach
    if max_height >= SHRT_MAX or max_width >= SHRT_MAX:
        from skimage.transform import warp, AffineTransform
        # Convert 2x3 affine matrix to 3x3 for skimage
        affine_matrix_full_3x3 = np.vstack([affine_matrix, [0, 0, 1]])
        tform = AffineTransform(matrix=affine_matrix_full_3x3)
        im_mov_transformed = warp(
            im_mov_pad,
            inverse_map=tform.inverse,
            output_shape=(max_height, max_width),
            order=1,  # bilinear interpolation
            mode='constant',
            cval=0,
            preserve_range=True
        ).astype(im_ref.dtype) #.astype(np.uint8)
    else:
        im_mov_transformed = cv2.warpAffine(
            im_mov_pad,
            affine_matrix,
            (max_width, max_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0) if im_mov_pad.ndim == 3 else 0
        )

    return im_ref_pad, im_mov_pad, im_mov_transformed, affine_matrix

def align_single_channel3(ref_shape, im_mov, matrix_values):
    """Like align_single_channel2 but takes ref shape (h, w) instead of the ref image to save memory."""
    mov_shape = im_mov.shape

    max_height = max(ref_shape[0], mov_shape[0])
    max_width  = max(ref_shape[1], mov_shape[1])

    im_mov_pad = pad_to_shape(im_mov, (max_height, max_width))

    affine_matrix = np.array([
        [matrix_values[0], matrix_values[1], matrix_values[2]],
        [matrix_values[3], matrix_values[4], matrix_values[5]]
    ])

    if max_height >= SHRT_MAX or max_width >= SHRT_MAX:
        from skimage.transform import warp, AffineTransform
        affine_matrix_full_3x3 = np.vstack([affine_matrix, [0, 0, 1]])
        tform = AffineTransform(matrix=affine_matrix_full_3x3)
        im_mov_transformed = warp(
            im_mov_pad,
            inverse_map=tform.inverse,
            output_shape=(max_height, max_width),
            order=1,
            mode='constant',
            cval=0,
            preserve_range=True
        ).astype(im_mov.dtype)
    else:
        im_mov_transformed = cv2.warpAffine(
            im_mov_pad,
            affine_matrix,
            (max_width, max_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

    return im_mov_transformed, affine_matrix

def align_single_channel4(ref_shape, im_mov, matrix_values):
    """Warp a single moving channel into the reference (H&E) frame.

    Unlike align_single_channel3, the warp output canvas is the reference shape
    exactly -- NOT max(ref, mov). The affine matrix is expressed in the
    reference pixel frame, so warping into a max(ref, mov)-sized canvas (e.g.
    when the moving image is taller than the reference) puts the result in a
    canvas of the wrong size and the channel appears shifted when stacked on
    the H&E. The moving image is sampled by coordinate, so it is NOT pre-padded.

    Args:
        ref_shape: (H, W[, ...]) of the reference image the matrix was fit to.
        im_mov: moving channel, 2D (H, W).
        matrix_values: 6 affine values [a, b, tx, c, d, ty] in the ref frame.
    """
    out_height, out_width = ref_shape[0], ref_shape[1]

    affine_matrix = np.array([
        [matrix_values[0], matrix_values[1], matrix_values[2]],
        [matrix_values[3], matrix_values[4], matrix_values[5]]
    ])

    if out_height >= SHRT_MAX or out_width >= SHRT_MAX:
        from skimage.transform import warp, AffineTransform
        affine_matrix_full_3x3 = np.vstack([affine_matrix, [0, 0, 1]])
        tform = AffineTransform(matrix=affine_matrix_full_3x3)
        im_mov_transformed = warp(
            im_mov,
            inverse_map=tform.inverse,
            output_shape=(out_height, out_width),
            order=1,
            mode='constant',
            cval=0,
            preserve_range=True
        ).astype(im_mov.dtype)
    else:
        im_mov_transformed = cv2.warpAffine(
            im_mov,
            affine_matrix,
            (out_width, out_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

    return im_mov_transformed, affine_matrix

def transform_points(points, affine_matrix):
    """
    Apply affine transformation to a set of points.
    
    Args:
        points (np.ndarray): Array of points with shape (N, 2) where N is the number of points
        affine_matrix (np.ndarray): 2x3 affine transformation matrix
        
    Returns:
        np.ndarray: Transformed points with shape (N, 2)
    """
    # Add homogeneous coordinate (1) to each point
    points_homogeneous = np.hstack([points, np.ones((points.shape[0], 1))])
    
    # Apply transformation
    transformed_points = points_homogeneous @ affine_matrix.T
    
    return transformed_points

def compute_rmse(points1, points2):
    """
    Compute squared differences between corresponding points in two sets.
    
    Args:
        points1 (np.ndarray): First set of points with shape (N, 2)
        points2 (np.ndarray): Second set of points with shape (N, 2)
        
    Returns:
        np.ndarray: Array of squared differences for each point pair
    """
    # Ensure points are numpy arrays
    points1 = np.array(points1)
    points2 = np.array(points2)
    
    # Check if shapes match
    if points1.shape != points2.shape:
        raise ValueError("Point sets must have the same shape")
    
    # Compute squared differences for each point pair
    squared_diff = (points1[:, 0] - points2[:, 0])**2 + (points1[:, 1] - points2[:, 1])**2

    # Calculate mean and standard deviation of squared differences
    mean_squared_diff = np.mean(squared_diff)
    std_squared_diff = np.std(squared_diff)
    
    # Calculate RMSE (Root Mean Square Error)
    rmse = np.sqrt(mean_squared_diff)
    
    return squared_diff, mean_squared_diff, std_squared_diff, rmse



def visualize_results(im_ref, im_mov, im_transformed):
    plt.figure(figsize=(15, 5))
    plt.subplot(131)
    plt.imshow(im_ref)
    plt.title('Reference Image')
    plt.subplot(132)
    plt.imshow(im_mov)
    plt.title('Moving Image')
    plt.subplot(133)
    plt.imshow(im_transformed)
    plt.title('Transformed Image')
    plt.show()

if __name__ == "__main__":
    # Example usage
    pth_ref = '<REFERENCE_IMAGE>.tif'
    pth_mov = '<MOVING_IMAGE>.tif'
    
    # Your affine matrix from ImageJ
    matrix_values = [0.015459056641368584, 0.5043930463135655, 0.49600105878056483, -0.018173875222335642, 622.22594317231, 672.8765922759432]
    
    # Align images
    im_ref, im_mov, im_transformed = align_images(pth_ref, pth_mov, matrix_values)
    
    # Visualize results
    visualize_results(im_ref, im_mov, im_transformed)