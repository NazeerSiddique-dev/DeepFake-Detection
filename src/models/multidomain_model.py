import tensorflow as tf
from tensorflow.keras.layers import Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

from .rgb_branch import build_rgb_branch
from .fft_branch import build_fft_branch
from .noise_branch import build_noise_branch
from .fusion import build_fusion_head

def build_multidomain_model(cfg, branches=("rgb", "fft", "noise")):
    """
    Builds and compiles the Multi-Domain Deepfake Detector model based on config.
    Supports turning on/off specific branches for ablation studies.
    """
    img_h = cfg['image']['height']
    img_w = cfg['image']['width']
    
    inputs = []
    features = []
    
    if "rgb" in branches:
        inp_rgb = Input(shape=(img_h, img_w, 3), name="input_rgb")
        inputs.append(inp_rgb)
        feat_rgb = build_rgb_branch(inp_rgb, cfg['model']['rgb_feature_dim'])
        features.append(feat_rgb)
        
    if "fft" in branches:
        inp_fft = Input(shape=(img_h, img_w, 1), name="input_fft")
        inputs.append(inp_fft)
        feat_fft = build_fft_branch(inp_fft, cfg['model']['fft_feature_dim'])
        features.append(feat_fft)
        
    if "noise" in branches:
        inp_noise = Input(shape=(img_h, img_w, 3), name="input_noise")
        inputs.append(inp_noise)
        feat_noise = build_noise_branch(inp_noise, cfg['model']['noise_feature_dim'])
        features.append(feat_noise)
        
    if not features:
        raise ValueError("At least one branch must be specified.")
        
    # Fusion head
    output = build_fusion_head(features, cfg['model']['fusion_dim'], cfg['model']['dropout'])
    
    # Create the model
    model_name = "DeepFakeDetector_" + "_".join(branches)
    model = Model(inputs=inputs, outputs=output, name=model_name)
    
    # Compile
    model.compile(
        optimizer=Adam(learning_rate=cfg['training']['learning_rate']),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
    )
    
    return model
