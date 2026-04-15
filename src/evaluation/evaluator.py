import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve, auc
import logging

from ..data.dataset import MultiDomainDataset
from .metrics import compute_metrics, compute_source_metrics
from .error_analysis import save_error_analysis

logger = logging.getLogger(__name__)

class Evaluator:
    def __init__(self, model, cfg, metadata_path, branches=("rgb", "fft", "noise")):
        self.model = model
        self.cfg = cfg
        self.threshold = cfg['inference']['threshold']
        self.branches = branches
        self.test_dataset = MultiDomainDataset(metadata_path, cfg, split='test', branches=branches)
        
        # Load test metadata to align paths and sources with predictions
        df = pd.read_csv(metadata_path)
        self.test_meta = df[df['split'] == 'test'].copy()
        
    def _predict(self):
        """Generates predictions for the test set."""
        y_true, y_prob, paths, sources = [], [], [], []
        
        # Since we might skip corrupted images in the generator, we need to collect the actual outputs
        # from a manual iteration over the file list rather than using `model.predict()` on a continuous generator.
        batch_size = self.cfg['training']['batch_size']
        
        from ..data.preprocessing import load_image_helper # Inline helper to match generator behavior
        from ..data.fft import compute_fft_spectrum
        from ..data.noise import compute_noise_residual
        from ..data.preprocessing import load_and_preprocess
        
        img_size = (self.cfg['image']['width'], self.cfg['image']['height'])
        nk = self.cfg['noise']['gaussian_kernel_size']
        ns = self.cfg['noise']['sigma']
        
        for start_idx in range(0, len(self.test_meta), batch_size):
            batch_df = self.test_meta.iloc[start_idx:start_idx+batch_size]
            
            rgb_b, fft_b, noise_b, batch_labels, batch_paths, batch_sources = [], [], [], [], [], []
            
            for _, row in batch_df.iterrows():
                img = load_and_preprocess(row['path'], img_size[0], img_size[1])
                if img is None: continue
                
                if "rgb" in self.branches: rgb_b.append(img)
                if "fft" in self.branches: fft_b.append(compute_fft_spectrum(img))
                if "noise" in self.branches: noise_b.append(compute_noise_residual(img, nk, ns))
                
                batch_labels.append(row['label'])
                batch_paths.append(row['path'])
                batch_sources.append(row['source'])
                
            if not batch_labels: continue
            
            inputs = {}
            if "rgb" in self.branches: inputs["input_rgb"] = np.array(rgb_b, dtype=np.float32)
            if "fft" in self.branches: inputs["input_fft"] = np.array(fft_b, dtype=np.float32)
            if "noise" in self.branches: inputs["input_noise"] = np.array(noise_b, dtype=np.float32)
            
            probs = self.model.predict(inputs, verbose=0).flatten()
            
            y_prob.extend(probs)
            y_true.extend(batch_labels)
            paths.extend(batch_paths)
            sources.extend(batch_sources)
            
        return pd.DataFrame({
            'path': paths,
            'source': sources,
            'true_label': y_true,
            'p_fake': y_prob
        })

    def run_evaluation(self):
        logger.info("Running evaluation on test set...")
        pred_df = self._predict()
        y_true = pred_df['true_label'].values
        y_prob = pred_df['p_fake'].values
        y_pred = (y_prob >= self.threshold).astype(int)
        pred_df['pred_label'] = y_pred
        
        # 1. Overall Metrics
        overall = compute_metrics(y_true, y_prob, self.threshold)
        with open('outputs/metrics/overall_metrics.json', 'w') as f:
            json.dump(overall, f, indent=2)
            
        # 2. Source Metrics
        source_df = compute_source_metrics(pred_df, self.threshold)
        source_df.to_csv('outputs/metrics/source_metrics.csv', index=False)
        
        # 3. Plots
        self._plot_confusion_matrix(y_true, y_pred)
        self._plot_roc_curve(y_true, y_prob)
        self._plot_pr_curve(y_true, y_prob)
        
        # 4. Error Analysis
        save_error_analysis(pred_df)
        
        logger.info("Evaluation complete. Results saved in outputs/")
        return overall
        
    def _plot_confusion_matrix(self, y_true, y_pred):
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(6,5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Real", "Fake"], yticklabels=["Real", "Fake"])
        plt.ylabel("Actual")
        plt.xlabel("Predicted")
        plt.title("Confusion Matrix")
        plt.tight_layout()
        plt.savefig("outputs/plots/confusion_matrix.png", dpi=120)
        plt.close()
        
    def _plot_roc_curve(self, y_true, y_prob):
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        plt.figure(figsize=(6,5))
        plt.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.4f}")
        plt.plot([0,1],[0,1],"k--",lw=1)
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig("outputs/plots/roc_curve.png", dpi=120)
        plt.close()
        
    def _plot_pr_curve(self, y_true, y_prob):
        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = auc(rec, prec)
        plt.figure(figsize=(6,5))
        plt.plot(rec, prec, lw=2, label=f"PR-AUC = {pr_auc:.4f}")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curve")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig("outputs/plots/precision_recall_curve.png", dpi=120)
        plt.close()
