from .rgb_branch import build_branch

def build_fft_branch(inputs, feature_dim):
    """
    Builds the FFT branch processing the frequency spectrum.
    Re-uses the same lightweight CNN architecture but operates on independent weights.
    """
    return build_branch(inputs, feature_dim, name_prefix="fft")
