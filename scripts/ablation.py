#!/usr/bin/env python3
import os
import yaml
import logging
import gc
import tensorflow as tf

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training.trainer import Trainer

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def main():
    with open('config.yaml', 'r') as f:
        cfg = yaml.safe_load(f)
        
    metadata_path = 'data/splits/metadata.csv'
    
    # 4 Experiments
    experiments = [
        {"name": "RGB only",       "branches": ("rgb",)},
        {"name": "RGB + FFT",      "branches": ("rgb", "fft")},
        {"name": "RGB + Noise",    "branches": ("rgb", "noise")},
        {"name": "RGB+FFT+Noise",  "branches": ("rgb", "fft", "noise")}
    ]
    
    for exp in experiments:
        logging.info(f"=== Starting Ablation: {exp['name']} ===")
        
        # Clear session
        tf.keras.backend.clear_session()
        gc.collect()
        
        # Set seeds for reproducibility
        import random
        import numpy as np
        seed = cfg['seed']
        random.seed(seed)
        np.random.seed(seed)
        tf.random.set_seed(seed)
        
        trainer = Trainer(cfg, metadata_path, branches=exp['branches'])
        
        # Override save path for ablation
        model_name = exp['name'].replace(' ', '_').replace('+', 'plus')
        os.makedirs('outputs/ablation', exist_ok=True)
        trainer.model_save_path = f"outputs/ablation/model_{model_name}.keras"
        
        trainer.run()
        logging.info(f"=== Finished Ablation: {exp['name']} ===\n")

if __name__ == "__main__":
    main()
