#!/usr/bin/env python3
import os
import argparse
import yaml
import pandas as pd
import logging
from tensorflow.keras.models import load_model

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.inference.predictor import Predictor
from src.evaluation.metrics import compute_metrics

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def main():
    parser = argparse.ArgumentParser(description="Evaluate on an unseen external dataset")
    parser.add_argument("--dataset-dir", type=str, required=True, help="Path to unseen dataset containing 'real' and 'fake' subfolders")
    parser.add_argument("--model", type=str, required=True, help="Path to trained model (.keras)")
    args = parser.parse_args()
    
    with open('config.yaml', 'r') as f:
        cfg = yaml.safe_load(f)
        
    model = load_model(args.model)
    predictor = Predictor(model, cfg)
    
    unseen_files = []
    
    real_dir = os.path.join(args.dataset_dir, 'real')
    fake_dir = os.path.join(args.dataset_dir, 'fake')
    
    if os.path.exists(real_dir):
        for fname in os.listdir(real_dir):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                unseen_files.append((os.path.join(real_dir, fname), 0))
                
    if os.path.exists(fake_dir):
        for fname in os.listdir(fake_dir):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                unseen_files.append((os.path.join(fake_dir, fname), 1))
                
    if not unseen_files:
        logging.error(f"No valid images found in {args.dataset_dir}/real or {args.dataset_dir}/fake")
        return
        
    print(f"Total Unseen Images: {len(unseen_files)}")
    
    # Run predictions
    y_true, y_prob = [], []
    for fpath, label in unseen_files:
        try:
            res = predictor.predict_single(fpath)
            y_prob.append(res['p_fake'])
            y_true.append(label)
        except Exception as e:
            logging.warning(f"Skipping {fpath}: {e}")
            
    # Compute metrics
    metrics = compute_metrics(y_true, y_prob, cfg['inference']['threshold'])
    
    print("\n" + "="*50)
    print("  UNSEEN EXTERNAL DATASET METRICS")
    print("="*50)
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:<12}: {v:.4f}")
        else:
            print(f"  {k:<12}: {v}")

if __name__ == "__main__":
    main()
