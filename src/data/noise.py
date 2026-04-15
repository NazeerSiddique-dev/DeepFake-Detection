import numpy as np
import cv2

def compute_noise_residual(image_array, kernel_size=5, sigma=1.0):
    """
    Extract high-frequency residual information from an image.
    Expects a float32 RGB image in [0, 1].
    Returns a normalized 3-channel residual image (H, W, 3).
    """
    # Convert to uint8 for GaussianBlur
    img_uint8 = (image_array * 255).astype(np.uint8)
    
    # Apply Gaussian Blur
    blurred = cv2.GaussianBlur(img_uint8, (kernel_size, kernel_size), sigmaX=sigma, sigmaY=sigma)
    
    # Compute residual: Original - Blurred
    residual = img_uint8.astype(np.float32) - blurred.astype(np.float32)
    
    # Normalize to [0, 1]
    residual -= residual.min()
    if residual.max() > 0:
        residual /= residual.max()
        
    return residual.astype(np.float32)
