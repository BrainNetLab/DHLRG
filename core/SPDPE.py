import numpy as np

def SPDPE(phase_array, I=20):
    """
    Compute SPDPE (Symbolic Phase Difference Permutation Entropy).
    Reference: Measuring multivariate phase synchronization with symbolization and permutation.

    Parameters
    ----------
    phase_array : np.ndarray
        Phase matrix, shape = (time, nodes).
    I : int
        Number of segments for phase difference in [-2*pi, 2*pi].

    Returns
    -------
    spdpe : float
        Value between 0 and 1. Larger means stronger coupling.
    """
    phase = np.asarray(phase_array, dtype=float)
    if phase.ndim != 2:
        raise ValueError("phase_array must be a 2D array with shape (time, nodes)")

    T, N = phase.shape
    if T == 0 or N == 0:
        return 0.0

    # Precompute complex phases
    complex_phase = np.exp(1j * phase)  # (T, N)
    total = complex_phase.sum(axis=1, keepdims=True)  # (T, 1)
    other_sum = total - complex_phase  # (T, N)
    mean_phase = np.angle(other_sum)  # (T, N)
    phase_diff = phase - mean_phase  # (T, N)

    # Quantize phase_diff into I bins over [-2*pi, 2*pi]
    scale = I / (4.0 * np.pi)
    symbols = np.floor((phase_diff + 2.0 * np.pi) * scale).astype(np.int64)
    np.clip(symbols, 0, I - 1, out=symbols)  # Ensure indices are within [0, I-1]

    # Count symbol patterns
    if N <= 8 and (I ** N) < (1 << 62):
        # Fast integer encoding for small N
        powers = I ** np.arange(N - 1, -1, -1, dtype=np.int64)
        codes = symbols @ powers
        _, counts = np.unique(codes, return_counts=True)
    else:
        _, counts = np.unique(symbols, axis=0, return_counts=True)

    pmf = counts.astype(float) / T
    spdpe = 1.0 + np.sum(pmf * np.log2(pmf)) / np.log2(T + 1e-5)

    return float(spdpe)