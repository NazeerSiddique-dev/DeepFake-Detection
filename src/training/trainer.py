import os
import json
import logging
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from ..models.multidomain_model import build_multidomain_model
from ..data.dataset import MultiDomainDataset

logger = logging.getLogger(__name__)

class Trainer:
    def __init__(self, cfg, metadata_path, branches=("rgb", "fft", "noise")):
        self.cfg = cfg
        self.metadata_path = metadata_path
        self.branches = branches
        
        self.train_dataset = MultiDomainDataset(metadata_path, cfg, split='train', branches=branches)
        self.val_dataset = MultiDomainDataset(metadata_path, cfg, split='val', branches=branches)
        
        self.model = build_multidomain_model(cfg, branches=branches)
        self.model_save_path = os.path.join('models', 'best_multidomain_detector.keras')
        
    def _get_callbacks(self):
        callbacks = [
            EarlyStopping(
                monitor="val_auc", 
                mode="max", 
                patience=self.cfg['training']['early_stop_patience'],
                restore_best_weights=True,
                verbose=1
            ),
            ModelCheckpoint(
                self.model_save_path, 
                monitor="val_auc", 
                mode="max",
                save_best_only=True, 
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor="val_auc", 
                mode="max", 
                factor=0.5,
                patience=self.cfg['training']['reduce_lr_patience'], 
                min_lr=1e-7, 
                verbose=1
            )
        ]
        return callbacks
        
    def run(self):
        logger.info(f"Starting training with branches: {self.branches}")
        
        # We don't pass class_weight to Keras fit since it's not supported for python generators.
        # The dataset is perfectly balanced in the splits (6k real, 6k fake).
        history = self.model.fit(
            self.train_dataset.generator(),
            steps_per_epoch=self.train_dataset.get_steps_per_epoch(),
            epochs=self.cfg['training']['epochs'],
            validation_data=self.val_dataset.generator(),
            validation_steps=self.val_dataset.get_steps_per_epoch(),
            callbacks=self._get_callbacks(),
            verbose=1
        )
        
        # Save training history
        hist_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
        os.makedirs('outputs/metrics', exist_ok=True)
        with open('outputs/metrics/training_history.json', 'w') as f:
            json.dump(hist_dict, f, indent=2)
            
        logger.info("Training complete and history saved.")
        return history
