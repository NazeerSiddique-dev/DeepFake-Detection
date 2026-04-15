import numpy as np
import cv2
import random

def get_augmentation_pipeline():
    """
    Returns a function that applies mild data augmentation.
    """
    def augment(image_array):
        """
        Apply mild augmentation to a float32 [0, 1] RGB image.
        Returns the augmented image in the same format.
        """
        img_uint8 = (image_array * 255).astype(np.uint8)
        h, w = img_uint8.shape[:2]
        
        # 1. Random horizontal flip (50% chance)
        if random.random() < 0.5:
            img_uint8 = cv2.flip(img_uint8, 1)
            
        # 2. Random rotation (-10 to 10 degrees)
        angle = random.uniform(-10, 10)
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        img_uint8 = cv2.warpAffine(img_uint8, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        
        # 3. Random brightness and contrast (mild)
        alpha = random.uniform(0.85, 1.15)  # contrast control
        beta = random.uniform(-20, 20)      # brightness control
        img_uint8 = cv2.convertScaleAbs(img_uint8, alpha=alpha, beta=beta)
        
        # Optionally add slight translation/zoom here, but affine rotation covers some of this.
        
        return img_uint8.astype(np.float32) / 255.0
        
    return augment
