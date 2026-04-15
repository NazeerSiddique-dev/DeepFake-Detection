#!/usr/bin/env python3
import os
import argparse
import yaml
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Adjust path for importing from src
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.preprocessing import load_and_preprocess
from src.data.fft import compute_fft_spectrum
from src.data.noise import compute_noise_residual

def visualize(image_path, cfg):
    img = load_and_preprocess(image_path, cfg['image']['width'], cfg['image']['height'])
    if img is None:
        print(f"Failed to load {image_path}")
        return
        
    fft_img = compute_fft_spectrum(img)
    noise_img = compute_noise_residual(img, cfg['noise']['gaussian_kernel_size'], cfg['noise']['sigma'])
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"Representations: {Path(image_path).name}", fontsize=14)
    
    axes[0].imshow(img)
    axes[0].set_title("Original RGB")
    axes[0].axis("off")
    
    axes[1].imshow(fft_img[:, :, 0], cmap="inferno")
    axes[1].set_title("FFT Spectrum")
    axes[1].axis("off")
    
    axes[2].imshow(noise_img)
    axes[2].set_title("Noise / Residual")
    axes[2].axis("off")
    
    os.makedirs('outputs/visualizations', exist_ok=True)
    out_path = f"outputs/visualizations/repr_{Path(image_path).name}"
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    print(f"Saved visualization to {out_path}")
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Visualize image representations")
    parser.add_argument("--image", type=str, help="Path to specific image")
    args = parser.parse_args()
    
    with open('config.yaml', 'r') as f:
        cfg = yaml.safe_load(f)
        
    if args.image:
        visualize(args.image, cfg)
    else:
        # Pick random samples if metadata exists
        meta_path = 'data/splits/metadata.csv'
        if os.path.exists(meta_path):
            df = pd.read_csv(meta_path)
            for source in df['source'].unique():
                sample = df[df['source'] == source].sample(1).iloc[0]
                visualize(sample['path'], cfg)
        else:
            print("No image provided and metadata.csv not found.")
            
if __name__ == "__main__":
    main()
