from tensorflow.keras.layers import Conv2D, BatchNormalization, Activation, MaxPooling2D, GlobalAveragePooling2D, Dense

def build_branch(x, feature_dim, name_prefix):
    """
    Lightweight CNN branch architecture.
    Applies Conv-BN-ReLU-MaxPool blocks followed by GAP and a Dense layer.
    """
    filters = [32, 64, 128]
    
    for i, f in enumerate(filters):
        x = Conv2D(f, (3, 3), padding="same", name=f"{name_prefix}_conv{i+1}")(x)
        x = BatchNormalization(name=f"{name_prefix}_bn{i+1}")(x)
        x = Activation("relu", name=f"{name_prefix}_relu{i+1}")(x)
        
        if i < 2:  # MaxPool after first two blocks only
            x = MaxPooling2D((2, 2), name=f"{name_prefix}_pool{i+1}")(x)
            
    x = GlobalAveragePooling2D(name=f"{name_prefix}_gap")(x)
    x = Dense(feature_dim, activation="relu", name=f"{name_prefix}_feat")(x)
    
    return x

def build_rgb_branch(inputs, feature_dim):
    """Builds the RGB branch processing the spatial image."""
    return build_branch(inputs, feature_dim, name_prefix="rgb")
