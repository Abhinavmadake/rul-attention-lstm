import numpy as np


def window_features(windows):
    """Mean and linear trend slope per channel, using only data inside each window."""
    n_windows, length, n_channels = windows.shape
    time = np.arange(length, dtype=np.float64)
    centered_time = time - time.mean()
    means = windows.mean(axis=1)
    slopes = np.einsum("t,ntc->nc", centered_time, windows) / (centered_time**2).sum()
    features = np.empty((n_windows, 2 * n_channels), dtype=np.float32)
    features[:, 0::2] = means
    features[:, 1::2] = slopes
    return features
