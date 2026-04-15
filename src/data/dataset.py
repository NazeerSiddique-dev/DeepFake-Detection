import os
import random
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight

from .preprocessing import load_and_preprocess
from .fft import compute_fft_spectrum
from .noise import compute_noise_residual
from .augmentation import get_augmentation_pipeline

class MultiDomainDataset:
    def __init__(self, metadata_path, cfg, split='train', branches=("rgb", "fft", "noise")):
        """
        Initializes the dataset generator for multi-domain deepfake detection.
        """
        self.cfg = cfg
        self.split = split
        self.branches = branches
        
        # Load metadata
        df = pd.read_csv(metadata_path)
        self.metadata = df[df['split'] == split].copy()
        
        # Use configured seed for reproducibility
        self.metadata = self.metadata.sample(frac=1, random_state=cfg['seed']).reset_index(drop=True)
        
        self.file_list = list(zip(self.metadata['path'], self.metadata['label']))
        self.augment_fn = get_augmentation_pipeline() if split == 'train' else None
        
        self.batch_size = cfg['training']['batch_size']
        self.img_size = (cfg['image']['width'], cfg['image']['height'])
        self.noise_k = cfg['noise']['gaussian_kernel_size']
        self.noise_sigma = cfg['noise']['sigma']

    def compute_class_weights(self):
        """Computes class weights for handling class imbalance (only useful for train)."""
        labels = self.metadata['label'].values
        classes = np.unique(labels)
        weights = compute_class_weight("balanced", classes=classes, y=labels)
        return {int(c): float(w) for c, w in zip(classes, weights)}
        
    def get_steps_per_epoch(self):
        return len(self.file_list) // self.batch_size
        
    def generator(self):
        """
        Yields (dict_of_inputs, label_batch).
        Keys match model Input layer names: input_rgb, input_fft, input_noise.
        All representations are derived from the SAME (augmented) image.
        """
        while True:
            # Shuffle files at the start of each epoch
            random.shuffle(self.file_list)
            
            for start_idx in range(0, len(self.file_list) - self.batch_size + 1, self.batch_size):
                batch = self.file_list[start_idx : start_idx + self.batch_size]
                
                rgb_batch, fft_batch, noise_batch, labels = [], [], [], []
                
                for path, label in batch:
                    # 1. Load and preprocess
                    img = load_and_preprocess(path, self.img_size[0], self.img_size[1])
                    if img is None:
                        continue # Skip corrupted images
                        
                    # 2. Augment (only for training)
                    if self.augment_fn is not None:
                        img = self.augment_fn(img)
                        
                    # 3. Generate requested representations
                    if "rgb" in self.branches:
                        rgb_batch.append(img)
                    if "fft" in self.branches:
                        fft_batch.append(compute_fft_spectrum(img))
                    if "noise" in self.branches:
                        noise_batch.append(compute_noise_residual(img, self.noise_k, self.noise_sigma))
                        
                    labels.append(float(label))
                    
                if not labels:
                    continue # Empty batch
                    
                # 4. Prepare inputs dictionary for Keras 3
                inputs = {}
                if "rgb" in self.branches:
                    inputs["input_rgb"] = np.array(rgb_batch, dtype=np.float32)
                if "fft" in self.branches:
                    inputs["input_fft"] = np.array(fft_batch, dtype=np.float32)
                if "noise" in self.branches:
                    inputs["input_noise"] = np.array(noise_batch, dtype=np.float32)
                    
                yield inputs, np.array(labels, dtype=np.float32)
