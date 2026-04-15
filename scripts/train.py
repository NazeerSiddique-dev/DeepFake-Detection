#!/usr/bin/env python3
import os
import yaml
import logging

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training.trainer import Trainer

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def main():
    with open('config.yaml', 'r') as f:
        cfg = yaml.safe_load(f)
        
    metadata_path = 'data/splits/metadata.csv'
    if not os.path.exists(metadata_path):
        logging.error("Metadata not found. Please run scripts/prepare_dataset.py first.")
        return
        
    # Set seeds for reproducibility
    import random
    import numpy as np
    import tensorflow as tf
    seed = cfg['seed']
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    
    trainer = Trainer(cfg, metadata_path, branches=("rgb", "fft", "noise"))
    trainer.run()
    
if __name__ == "__main__":
    main()
