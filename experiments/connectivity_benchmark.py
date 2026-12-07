import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import pandas as pd
import numpy as np
from itertools import combinations
from scipy.signal import hilbert
from joblib import Parallel, delayed
from core.utils import load_data_mat

def batch_spdpe(X, subsets, I, chunk_size=1024):
    """
    Vectorized SPDPE over many subsets of a phase matrix.
    X       : (T, N) phase matrix
    subsets : (S, k) int array of node indices
    I       : number of symbol bins
    """
    X = np.asarray(X, dtype=float)
    subsets = np.asarray(subsets, dtype=int)
    T, N = X.shape
    S, k = subsets.shape
    if S == 0:
        return np.zeros(0, dtype=float)

    log_T = np.log2(T + 1e-5)
    scale = I / (4.0 * np.pi)
    powers = I ** np.arange(k - 1, -1, -1, dtype=np.int64)
    n_bins = I ** k
    weights = np.zeros(S, dtype=float)

    for s0 in range(0, S, chunk_size):
        s1 = min(s0 + chunk_size, S)
        sub = subsets[s0:s1]
        phase = X[:, sub]
        cp = np.exp(1j * phase)
        total = cp.sum(axis=2, keepdims=True)
        other = total - cp
        mean_phase = np.angle(other)
        phase_diff = phase - mean_phase
        symbols = np.floor((phase_diff + 2.0 * np.pi) * scale).astype(np.int64)
        np.clip(symbols, 0, I - 1, out=symbols)
        codes = symbols @ powers

        for c in range(s1 - s0):
            counts = np.bincount(codes[:, c], minlength=n_bins)
            counts = counts[counts > 0]
            pmf = counts / T
            weights[s0 + c] = 1.0 + np.sum(pmf * np.log2(pmf)) / log_T
    return weights

def fast_double_edge_swap(edges, nswap, seed=None, max_tries_factor=50):
    """
    Degree-preserving double edge swap on a simple undirected graph.
    edges is (E, 2) with u < v. Returns (swapped_edges, n_success).
    """
    edges = np.asarray(edges, dtype=np.int64)
    E = edges.shape[0]
    if E < 4 or nswap <= 0:
        return edges.copy(), 0

    edges = edges.copy()
    edge_set = set(map(tuple, edges))
    rng = np.random.default_rng(seed)
    n_success = 0
    tries = 0
    max_tries = max_tries_factor * nswap

    while n_success < nswap and tries < max_tries:
        tries += 1
        i1, i2 = rng.integers(0, E, size=2)
        if i1 == i2:
            continue
        a, b = edges[i1]
        c, d = edges[i2]
        if a == c or a == d or b == c or b == d:
            continue

        if rng.random() < 0.5:
            n1 = (a, c) if a < c else (c, a)
            n2 = (b, d) if b < d else (d, b)
        else:
            n1 = (a, d) if a < d else (d, a)
            n2 = (b, c) if b < c else (c, b)

        if n1[0] == n1[1] or n2[0] == n2[1]:
            continue
        if n1 in edge_set or n2 in edge_set:
            continue

        o1 = (a, b) if a < b else (b, a)
        o2 = (c, d) if c < d else (d, c)
        edge_set.discard(o1)
        edge_set.discard(o2)
        edge_set.add(n1)
        edge_set.add(n2)

        edges[i1, 0], edges[i1, 1] = n1
        edges[i2, 0], edges[i2, 1] = n2
        n_success += 1
    return edges, n_success

def count_closed_in_adj(A, triplets):
    """Count triplets whose three edges are all present in adjacency A."""
    if len(triplets) == 0:
        return 0
    i = triplets[:, 0]
    j = triplets[:, 1]
    k = triplets[:, 2]
    return int(np.count_nonzero(A[i, j] & A[i, k] & A[j, k]))

def process_single_window(X, I, sparsity_list, win_meta, pid, sz, band, n_surrogate, base_seed):
    """
    X: (T, N) phase matrix for one window.
    win_meta: dict with keys win_idx, win_start_sec,
              seizure_duration_sec, n_windows_total.
    Returns a list of dicts, one per sparsity level.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        return []
    T, N = X.shape
    if N < 3:
        return []

    edge_list = np.array(list(combinations(range(N), 2)), dtype=int)
    triplet_list = np.array(list(combinations(range(N), 3)), dtype=int)
    edge_weights = batch_spdpe(X, edge_list, I)
    tri_weights = batch_spdpe(X, triplet_list, I)

    results = []
    for sparsity in sparsity_list:
        if edge_weights.size == 0:
            continue

        th_edge = np.quantile(edge_weights, sparsity)
        th_tri = np.quantile(tri_weights, sparsity)
        real_edges = edge_list[edge_weights >= th_edge]
        valid_triplets = triplet_list[tri_weights >= th_tri]

        n_edges = real_edges.shape[0]
        n_triplets = valid_triplets.shape[0]
        if n_edges < 2 or n_triplets == 0:
            continue

        A = np.zeros((N, N), dtype=bool)
        A[real_edges[:, 0], real_edges[:, 1]] = True
        A[real_edges[:, 1], real_edges[:, 0]] = True

        degrees = A.sum(axis=1)
        mean_degree = float(degrees.mean())
        std_degree = float(degrees.std())
        density = n_edges / (N * (N - 1) / 2.0)

        real_closed = count_closed_in_adj(A, valid_triplets)
        RHO_real = real_closed / n_triplets

        nswap = max(100, n_edges * 10)
        null_closed_list = []
        swap_change_list = []
        real_edge_set = set(map(tuple, real_edges))
        denom_change = 2.0 * n_edges

        for surr_idx in range(n_surrogate):
            seed = (
                base_seed * 1000003
                + pid * 10000019
                + sz * 10007
                + win_meta["win_idx"] * 31
                + surr_idx * 7
                + I * 13
                + int(sparsity * 100) * 17
            ) & 0xFFFFFFFF

            swapped_edges, n_swap_success = fast_double_edge_swap(
                real_edges, nswap, seed=seed
            )
            if n_swap_success < nswap:
                continue

            A_rand = np.zeros((N, N), dtype=bool)
            A_rand[swapped_edges[:, 0], swapped_edges[:, 1]] = True
            A_rand[swapped_edges[:, 1], swapped_edges[:, 0]] = True

            null_closed_list.append(count_closed_in_adj(A_rand, valid_triplets))
            rand_edge_set = set(map(tuple, swapped_edges))
            swap_change_list.append(
                len(real_edge_set.symmetric_difference(rand_edge_set)) / denom_change
            )

        n_success = len(null_closed_list)
        swap_success_rate = n_success / n_surrogate

        base = {
            "patient": pid, "seizure": sz, "band": band,
            "I": I, "sparsity": sparsity,
            "n_channels": N, "n_edges": n_edges,
            "n_triplets_cand": n_triplets,
            "density": density,
            "mean_degree": mean_degree,
            "std_degree": std_degree,
            "RHO_real": RHO_real,
            "closed_real": real_closed,
            "swap_success_rate": swap_success_rate,
            "n_surrogate_ok": int(n_success),
        }
        base.update(win_meta)

        if n_success == 0:
            results.append({
                **base,
                "closed_null_mean": np.nan,
                "RHO_null_mean": np.nan,
                "RHO_null_std": np.nan,
                "RHO_null_q05": np.nan,
                "RHO_null_q95": np.nan,
                "Z": np.nan, "p": np.nan,
                "swap_efficiency": np.nan,
            })
            continue

        null_closed_arr = np.asarray(null_closed_list, dtype=float)
        null_rho_arr = null_closed_arr / n_triplets
        closed_null_mean = float(null_closed_arr.mean())
        RHO_null_mean = float(null_rho_arr.mean())
        RHO_null_std = float(null_rho_arr.std())
        RHO_null_q05 = float(np.quantile(null_rho_arr, 0.05))
        RHO_null_q95 = float(np.quantile(null_rho_arr, 0.95))
        sigma = max(RHO_null_std, 1e-4)
        z = (RHO_real - RHO_null_mean) / sigma
        p = (np.sum(null_rho_arr >= RHO_real) + 1) / (n_success + 1)
        swap_efficiency = float(np.mean(swap_change_list))

        results.append({
            **base,
            "closed_null_mean": closed_null_mean,
            "RHO_null_mean": RHO_null_mean,
            "RHO_null_std": RHO_null_std,
            "RHO_null_q05": RHO_null_q05,
            "RHO_null_q95": RHO_null_q95,
            "Z": z, "p": p,
            "swap_efficiency": swap_efficiency,
        })
    return results

def select_window_starts(T_samples, win_len_samples, n_windows):
    """Uniformly spaced window starts covering [0, T_samples - win_len_samples]."""
    max_start = T_samples - win_len_samples
    if max_start < 0 or n_windows <= 0:
        return np.array([], dtype=int)
    if n_windows == 1:
        return np.array([max_start // 2], dtype=int)
    return np.linspace(0, max_start, n_windows).astype(int)

def process_patient_seizure(data_T, fs, win_L, n_windows,
                            I_list, sparsity_list,
                            pid, sz, band, n_surrogate, base_seed):
    """
    data_T: (samples, channels) phase matrix.
    Samples n_windows uniformly covering the full ictal segment.
    """
    n_samples, n_channels = data_T.shape
    win_len_samples = int(win_L * fs)
    if n_samples < win_len_samples:
        print(f"[SKIP] P{pid} SZ{sz} {band}: segment shorter than one window")
        return []

    starts = select_window_starts(n_samples, win_len_samples, n_windows)
    seizure_dur_sec = n_samples / fs
    n_windows_total = len(starts)

    all_results = []
    for i, start in enumerate(starts):
        X = data_T[start:start + win_len_samples, :]
        win_meta = {
            "win_idx": i,
            "win_start_sec": float(start / fs),
            "seizure_duration_sec": float(seizure_dur_sec),
            "n_windows_total": int(n_windows_total),
        }
        for I in I_list:
            res_list = process_single_window(
                X, I, sparsity_list, win_meta,
                pid, sz, band, n_surrogate, base_seed,
            )
            all_results.extend(res_list)

    print(f"[INFO] P{pid} SZ{sz} {band}: "
          f"{n_windows_total} windows, {len(all_results)} rows")
    return all_results

if __name__ == "__main__":
    I_list = [20]
    sparsity_list = [0.5, 0.6, 0.7, 0.8]
    bands = ["Gamma", "HFO"]
    band_window = {
        "Gamma": {"win_L": 1.0, "n_windows": 20},
        "HFO": {"win_L": 0.5, "n_windows": 20},
    }
    n_surrogate = 100
    N_JOBS = 4
    base_random_seed = 42

    data_dir = "D:/1_Overall_Work/Xuanwu_database/processed_data/ictal_multichannel"
    save_dir = "../results/connectivity_benchmark"
    excel_path = "../data/SEEG/Patient_Information_Table.xlsx"
    os.makedirs(save_dir, exist_ok=True)

    df = pd.read_excel(excel_path, sheet_name="ictal")
    df["Pxxx"] = df["Pxxx"].ffill()
    df["patient"] = df["Pxxx"].str.extract(r"P(\d+)").astype(pd.Int64Dtype())
    df["seizure"] = df["SZxx"].str.extract(r"SZ(\d+)").astype(pd.Int64Dtype())
    df = df.dropna(subset=["patient", "seizure"])
    df["patient"] = df["patient"].astype(int)
    df["seizure"] = df["seizure"].astype(int)
    df = df[["patient", "seizure", "Pre", "Episode", "End", "fs"]]
    df = df.sort_values(["patient", "seizure"])
    df = df.groupby("patient").head(2).reset_index(drop=True)

    tasks = []
    for band in bands:
        for _, row in df.iterrows():
            pid = int(row["patient"])
            sz = int(row["seizure"])
            fs = int(row["fs"])
            fname = f"P{pid:03d}_SZ{sz:02d}_{band}.mat"
            fpath = os.path.join(data_dir, fname)
            if not os.path.exists(fpath):
                print(f"[WARNING] File not found: {fname}")
                continue

            try:
                data = load_data_mat(fpath)
                if data.ndim != 2 or data.shape[0] < 3:
                    print(f"[SKIP] P{pid:03d} SZ{sz:02d} {band}: bad shape {data.shape}")
                    continue

                Pre = int(row["Pre"])
                Episode = int(row["Episode"])
                End = int(row["End"])
                start_idx = (Episode - Pre) * fs
                end_idx = (End - Pre) * fs
                data_ = data[:, start_idx:end_idx]

                phase_ = np.angle(hilbert(data_, axis=1))
                data_T = phase_.T

                win_L = band_window[band]["win_L"]
                n_windows = band_window[band]["n_windows"]

                tasks.append((
                    data_T, fs, win_L, n_windows,
                    I_list, sparsity_list,
                    pid, sz, band, n_surrogate, base_random_seed,
                ))
            except Exception as e:
                print(f"[ERROR] P{pid:03d} SZ{sz:02d} {band}: {e}")

    print(f"Total tasks to process: {len(tasks)}")

    results_list = Parallel(n_jobs=N_JOBS, backend="loky", verbose=10)(
        delayed(process_patient_seizure)(*task) for task in tasks
    )

    all_results = [item for sublist in results_list for item in sublist]
    df_out = pd.DataFrame(all_results)
    df_out.to_pickle(os.path.join(save_dir, "RHO_Null_Model_All.pkl"))
    df_out.to_csv(os.path.join(save_dir, "RHO_Null_Model_All.csv"), index=False)

    print(f"Done! Processed {len(all_results)} results.")
    print(f"Results saved to: {save_dir}")