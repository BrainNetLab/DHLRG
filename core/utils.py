import numpy as np
import scipy.io as sio

_PREFERRED_KEYS = ("data_out", "data", "X", "signal", "eeg")

def load_data_mat(path_single_file, key=None):
    """
    Load a .mat file and return the signal array as 2D (channels, samples).
    Priority: explicit key -> _PREFERRED_KEYS -> largest non-meta array.
    1D arrays are reshaped to (1, T); 0D to (1, 1).
    """
    mat = sio.loadmat(path_single_file)

    if key is not None:
        arr = mat[key]
    else:
        arr = None
        for name in _PREFERRED_KEYS:
            if name in mat:
                arr = mat[name]
                break
        if arr is None:
            keys = [k for k in mat.keys() if not k.startswith("__")]
            if not keys:
                raise ValueError(f"No data variables found in {path_single_file}")
            arr = max((mat[k] for k in keys),
                      key=lambda a: np.asarray(a).size)

    arr = np.asarray(arr)
    if arr.ndim == 0:
        arr = arr.reshape(1, 1)
    elif arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr

def inspect_mat(path_single_file):
    """Debug helper: print the structure of a .mat file."""
    mat = sio.loadmat(path_single_file)
    print(f"File: {path_single_file}")
    for k, v in mat.items():
        if k.startswith("__"):
            continue
        arr = np.asarray(v)
        print(f"  key={k!r}  type={type(v).__name__}  "
              f"shape={arr.shape}  dtype={arr.dtype}")

def sliding_windows(Z, fs, L_sec, S_sec):
    """Z: (n_regions, time). Returns a list of (n_regions, L) windows."""
    L = int(L_sec * fs)
    S = int(S_sec * fs)
    T = Z.shape[1]
    starts = np.arange(0, T - L + 1, S)
    return [Z[:, s:s + L] for s in starts]

def significance_star(p):
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    return "ns"

def nice_axis_limits(all_data, max_ticks=5):
    data_max = np.nanmax(all_data)
    if data_max == 0:
        return 0, 1, np.linspace(0, 1, max_ticks)

    raw_step = data_max / (max_ticks - 1)
    exponent = np.floor(np.log10(raw_step))
    fraction = raw_step / 10 ** exponent

    if fraction <= 1:
        nice_fraction = 1
    elif fraction <= 2:
        nice_fraction = 2
    elif fraction <= 5:
        nice_fraction = 5
    else:
        nice_fraction = 10

    step = nice_fraction * 10 ** exponent
    ymax = np.ceil(data_max / step) * step + step
    ymin = 0
    yticks = np.arange(ymin, ymax + step / 2, step)
    return ymin, ymax, yticks

def cohens_d(x, y):
    x, y = np.array(x), np.array(y)
    nx, ny = len(x), len(y)
    dof = nx + ny - 2
    pooled_std = np.sqrt(
        ((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / dof
    )
    return (np.mean(x) - np.mean(y)) / pooled_std