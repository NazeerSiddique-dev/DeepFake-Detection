#!/usr/bin/env python3
import os
import argparse
import yaml
import logging
from tensorflow.keras.models import load_model

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.evaluator import Evaluator

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def main():
    parser = argparse.ArgumentParser(description="Evaluate deepfake model")
    parser.add_argument("--model", type=str, required=True, help="Path to trained model (.keras)")
    args = parser.parse_args()
    
    with open('config.yaml', 'r') as f:
        cfg = yaml.safe_load(f)
        
    metadata_path = 'data/splits/metadata.csv'
    
    logger = logging.getLogger(__name__)
    logger.info(f"Loading model from {args.model}")
    model = load_model(args.model)
    
    evaluator = Evaluator(model, cfg, metadata_path, branches=("rgb", "fft", "noise"))
    evaluator.run_evaluation()

if __name__ == "__main__":
    main()
