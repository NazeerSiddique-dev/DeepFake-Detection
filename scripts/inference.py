#!/usr/bin/env python3
import os
import argparse
import yaml
from tensorflow.keras.models import load_model

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.inference.predictor import Predictor

def main():
    parser = argparse.ArgumentParser(description="Run inference on images")
    parser.add_argument("--image", type=str, help="Path to single image")
    parser.add_argument("--input-dir", type=str, help="Path to directory of images")
    parser.add_argument("--model", type=str, required=True, help="Path to trained model (.keras)")
    parser.add_argument("--threshold", type=float, help="Classification threshold")
    args = parser.parse_args()
    
    with open('config.yaml', 'r') as f:
        cfg = yaml.safe_load(f)
        
    model = load_model(args.model)
    predictor = Predictor(model, cfg)
    
    if args.image:
        res = predictor.predict_single(args.image, args.threshold)
        print("========================================")
        print("Multi-Domain DeepFake Detector")
        print("========================================")
        print(f"Image       : {res['image']}")
        print(f"Prediction  : {res['prediction']}")
        print(f"P(Fake)     : {res['p_fake']:.4f}")
        print(f"Threshold   : {res['threshold']:.4f}")
        print("========================================")
        
    elif args.input_dir:
        predictor.predict_batch(args.input_dir, args.threshold)
        
    else:
        print("Please provide either --image or --input-dir")

if __name__ == "__main__":
    main()
