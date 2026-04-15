#!/usr/bin/env python3
import os
import yaml
import pandas as pd
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def get_file_list(base_dir, split_name, source_name, label):
    """Scan directory and return list of file dicts."""
    path = os.path.join(base_dir, split_name, source_name)
    if not os.path.exists(path):
        return []
        
    valid_exts = {'.jpg', '.jpeg', '.png', '.webp'}
    files = []
    
    for f in os.listdir(path):
        if Path(f).suffix.lower() in valid_exts:
            files.append({
                'path': os.path.join(path, f),
                'source': source_name,
                'label': label,
                'split': split_name
            })
    return files

def main():
    # Load config
    with open('config.yaml', 'r') as f:
        cfg = yaml.safe_load(f)
        
    dataset_root = cfg['dataset']['root']
    
    records = []
    
    # We support the structure as defined in the pre-split dataset
    # train1 -> train, validate -> val, test -> test
    splits_map = {
        'train1': 'train',
        'validate': 'val',
        'test': 'test'
    }
    
    source_labels = {
        'real': 0,
        'fake_gan': 1,
        'fake_diffusion': 1
    }
    
    for folder_name, split_canonical in splits_map.items():
        for source, label in source_labels.items():
            records.extend(get_file_list(dataset_root, folder_name, source, label))
            
    # Also support the raw format if present
    if not records and os.path.exists(os.path.join(dataset_root, 'raw')):
        logging.info("Falling back to raw structure.")
        # Simplified raw handling here (normally would split)
        # Assuming the splits are handled or dataset is already structured
    
    df = pd.DataFrame(records)
    
    # Convert local split names to canonical names if necessary
    df['split'] = df['split'].map(splits_map).fillna(df['split'])
    
    os.makedirs('data/splits', exist_ok=True)
    df.to_csv('data/splits/metadata.csv', index=False)
    
    # Print Summary
    print("\nDataset Summary")
    print("-" * 32)
    print(f"Real             : {len(df[df['source'] == 'real']):>5}")
    print(f"GAN Fake         : {len(df[df['source'] == 'fake_gan']):>5}")
    print(f"Diffusion Fake   : {len(df[df['source'] == 'fake_diffusion']):>5}")
    print(f"Total            : {len(df):>5}")
    print()
    for s in ['train', 'val', 'test']:
        print(f"{s.capitalize():<16} : {len(df[df['split'] == s]):>5}")
    print("-" * 32)
    
if __name__ == "__main__":
    main()
