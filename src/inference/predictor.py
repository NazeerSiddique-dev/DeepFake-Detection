import os
import numpy as np
import pandas as pd
from pathlib import Path

from ..data.preprocessing import load_and_preprocess
from ..data.fft import compute_fft_spectrum
from ..data.noise import compute_noise_residual

class Predictor:
    def __init__(self, model, cfg):
        self.model = model
        self.cfg = cfg
        self.threshold = cfg['inference']['threshold']
        self.img_size = (cfg['image']['width'], cfg['image']['height'])
        self.nk = cfg['noise']['gaussian_kernel_size']
        self.ns = cfg['noise']['sigma']
        
    def _prepare_inputs(self, image_path):
        img = load_and_preprocess(image_path, self.img_size[0], self.img_size[1])
        if img is None:
            raise ValueError(f"Could not load valid image from {image_path}")
            
        inputs = {
            "input_rgb": np.expand_dims(img, 0),
            "input_fft": np.expand_dims(compute_fft_spectrum(img), 0),
            "input_noise": np.expand_dims(compute_noise_residual(img, self.nk, self.ns), 0)
        }
        return inputs
        
    def predict_single(self, image_path, threshold=None):
        thr = threshold or self.threshold
        inputs = self._prepare_inputs(image_path)
        
        p_fake = float(self.model.predict(inputs, verbose=0)[0][0])
        label = "FAKE" if p_fake >= thr else "REAL"
        
        result = {
            "image": str(Path(image_path).name),
            "prediction": label,
            "p_fake": p_fake,
            "threshold": thr
        }
        return result
        
    def predict_batch(self, input_dir, threshold=None):
        thr = threshold or self.threshold
        
        valid_exts = {'.jpg', '.jpeg', '.png', '.webp'}
        files = [f for f in os.listdir(input_dir) if Path(f).suffix.lower() in valid_exts]
        
        results = []
        for f in files:
            try:
                res = self.predict_single(os.path.join(input_dir, f), thr)
                results.append({
                    "filename": res["image"],
                    "p_fake": round(res["p_fake"], 4),
                    "prediction": res["prediction"]
                })
            except Exception as e:
                print(f"Skipping {f}: {e}")
                
        df = pd.DataFrame(results)
        os.makedirs('outputs/predictions', exist_ok=True)
        df.to_csv('outputs/predictions/predictions.csv', index=False)
        return df
