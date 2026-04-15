import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)

def load_and_preprocess(image_path, width=224, height=224):
    """
    Load an image, convert to RGB, resize, and normalize to [0, 1].
    Handles corrupted images gracefully by returning None.
    """
    try:
        # Use imdecode to handle paths with special characters properly
        img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            logger.warning(f"Corrupted or invalid image: {image_path}")
            return None
            
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (width, height))
        
        # Normalize to [0, 1]
        img = img.astype(np.float32) / 255.0
        return img
    except Exception as e:
        logger.warning(f"Error loading image {image_path}: {e}")
        return None

def validate_image(image_path):
    """
    Quickly validate if an image can be opened and decoded.
    """
    try:
        img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        return img is not None
    except:
        return False
