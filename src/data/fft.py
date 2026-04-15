import numpy as np
import cv2

def compute_fft_spectrum(image_array):
    """
    Compute the FFT magnitude spectrum of an image.
    Expects a float32 RGB image in [0, 1].
    Returns a normalized single-channel spectrum (H, W, 1).
    """
    # Convert back to uint8 range for cvtColor
    img_uint8 = (image_array * 255).astype(np.uint8)
    gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    
    # 2D FFT and shift
    fshift = np.fft.fftshift(np.fft.fft2(gray))
    
    # Magnitude spectrum
    magnitude = np.abs(fshift)
    
    # Log scaling
    spectrum = np.log1p(magnitude)
    
    # Normalization to [0, 1]
    vmin, vmax = spectrum.min(), spectrum.max()
    if vmax > vmin:
        spectrum = (spectrum - vmin) / (vmax - vmin)
        
    # Return as (H, W, 1) float32 array
    return spectrum[:, :, np.newaxis].astype(np.float32)
