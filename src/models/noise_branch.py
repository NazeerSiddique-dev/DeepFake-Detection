from .rgb_branch import build_branch

def build_noise_branch(inputs, feature_dim):
    """
    Builds the Noise branch processing the high-frequency residual image.
    Re-uses the same lightweight CNN architecture but operates on independent weights.
    """
    return build_branch(inputs, feature_dim, name_prefix="noise")
