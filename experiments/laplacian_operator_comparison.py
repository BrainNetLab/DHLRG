"""
Experiment: compare four Laplacian operators on SEEG simplicial complexes.

Operators:
  A1 cross_01        : L_(0,1)^x  (vertex space)
  A2 multiorder_node : w1 L_(0,1)^x + w2 L_(0,2)^x, w_m = gamma_m / <K^(m)> (vertex space)
  B1 cross_12        : L_(1,2)^x  (edge space)
  B2 hodge_1         : B1^T B1 + B2 B2^T (edge space)
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import re
import json
import time
import argparse
import concurrent.futures
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.sparse import coo_matrix
from core.construct_simplicial_complexes import simplicial_complex_mvts, convert_to_scomplex_format
from core.utils import load_data_mat
from core.renormalize import renormalize_single_step
from core import scomplex

DEFAULT_DATA_DIR = r"../data/SEEG/processed_data/ictal_multichannel"
DEFAULT_EXCEL_PATH = r"../data/SEEG/Patient_Information_Table.xlsx"
DEFAULT_EXCEL_SHEET = "ictal"
DEFAULT_OUTPUT_DIR = r"../results/laplacian_experiment"

BANDS = ["Gamma", "HFO"]
BAND_WINDOW_SEC = {"Gamma": 1.0, "HFO": 0.5}
PERIODS = ["Pre", "Ictal", "Post"]
POST_DURATION_SEC = "auto"  # "auto" = ictal duration; or a float in seconds

N_WINDOWS = 30
I_SYMBOLS = 20
SPARSITY = 0.6
MAX_DIM = 2

TAU_MIN_EXP = -3
TAU_MAX_EXP = 3
N_TAU_SPECTRAL = 100
N_TAU_COARSE = 100

TAU_SPECTRAL = np.logspace(TAU_MIN_EXP, TAU_MAX_EXP, N_TAU_SPECTRAL)
TAU_COARSE = np.logspace(TAU_MIN_EXP, TAU_MAX_EXP, N_TAU_COARSE)

SIP_EPS = 0.2
EPS_EIG = 1e-9
C_FLOOR = 1e-12

MULTIORDER_WEIGHTS = {"01": 1.0, "02": 1.0}

# RG is only run for DETAILED_RG_CASES and only for single cross-order operators.
DETAILED_RG_CASES = []  # e.g. [(8, 1, "Ictal")]
RG_OPERATORS = ["cross_01", "cross_12"]
N_RG_STEPS = 3

OPERATOR_ORDER = ["cross_01", "multiorder_node", "cross_12", "hodge_1"]
SAMPLE_ID_RE = re.compile(
    r"^P(?P<patient>\d+)_SZ(?P<seizure>\d+)_(?P<band>[^_]+)_(?P<period>[^_]+)_W(?P<window_idx>\d+)$"
)

def sample_id_from_meta(meta):
    return (
        f"P{meta['patient']:03d}_SZ{meta['seizure']:02d}_"
        f"{meta['band']}_{meta['period']}_W{meta['window_idx']:02d}"
    )

def unit_id_from_meta(meta):
    return (
        f"P{meta['patient']:03d}_SZ{meta['seizure']:02d}_"
        f"{meta['band']}_{meta['period']}"
    )

def as_dense_symmetric(matrix):
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    matrix = np.asarray(matrix, dtype=float)
    return 0.5 * (matrix + matrix.T)

def load_manifest(excel_path, sheet_name):
    df = pd.read_excel(excel_path, sheet_name=sheet_name)
    required = ["Pxxx", "SZxx", "Pre", "Episode", "End", "fs"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Annotation sheet is missing columns: {missing}")

    df["Pxxx"] = df["Pxxx"].ffill()
    df["patient"] = df["Pxxx"].astype(str).str.extract(r"P(\d+)", expand=False)
    df["seizure"] = df["SZxx"].astype(str).str.extract(r"SZ(\d+)", expand=False)
    df = df.dropna(subset=["patient", "seizure", "Pre", "Episode", "End", "fs"]).copy()
    df["patient"] = df["patient"].astype(int)
    df["seizure"] = df["seizure"].astype(int)
    for col in ["Pre", "Episode", "End", "fs"]:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(int)

    df = df.sort_values(["patient", "seizure"]).reset_index(drop=True)
    return df[["patient", "seizure", "Pre", "Episode", "End", "fs"]]

def resolve_post_duration(case_info):
    if POST_DURATION_SEC == "auto":
        return max(1.0, float(case_info["End"] - case_info["Episode"]))
    return float(POST_DURATION_SEC)

def period_bounds_sec(case_info, period):
    pre = int(case_info["Pre"])
    episode = int(case_info["Episode"])
    end = int(case_info["End"])
    if period == "Pre":
        return 0.0, float(episode - pre)
    if period == "Ictal":
        return float(episode - pre), float(end - pre)
    if period == "Post":
        post_dur = resolve_post_duration(case_info)
        return float(end - pre), float(end - pre) + post_dur
    raise ValueError(f"Unknown period: {period}")

def load_period_windows(data_dir, case_info, band, period, n_windows=N_WINDOWS):
    pid = int(case_info["patient"])
    sz = int(case_info["seizure"])
    fs = int(case_info["fs"])
    fname = f"P{pid:03d}_SZ{sz:02d}_{band}.mat"
    fpath = os.path.join(data_dir, fname)
    if not os.path.exists(fpath):
        raise FileNotFoundError(f"Missing recording: {fpath}")

    data = np.asarray(load_data_mat(fpath), dtype=float)
    total_len = int(data.shape[1])

    t_start_sec, t_end_sec = period_bounds_sec(case_info, period)
    p_start = int(round(t_start_sec * fs))
    p_end = int(round(t_end_sec * fs))
    p_start = max(0, p_start)
    p_end = min(total_len, p_end)

    win_n = int(round(BAND_WINDOW_SEC[band] * fs))
    max_start = (p_end - p_start) - win_n
    if max_start < 0:
        raise ValueError(
            f"{period} duration ({p_end - p_start} samples) shorter than window ({win_n} samples)"
        )

    if n_windows == 1:
        starts = [p_start + max_start // 2]
    else:
        starts = np.linspace(p_start, p_start + max_start, n_windows).astype(int)

    X_list, meta_list = [], []
    for i, start in enumerate(starts):
        stop = start + win_n
        X = data[:, start:stop]
        if X.shape[1] != win_n:
            continue
        meta = {
            "patient": pid,
            "seizure": sz,
            "band": band,
            "period": period,
            "window_idx": i,
            "fs": fs,
            "file": fname,
            "start_sample": int(start),
            "end_sample": int(stop),
            "start_sec_rel_pre": float(start / fs),
            "end_sec_rel_pre": float(stop / fs),
        }
        X_list.append(X)
        meta_list.append(meta)

    if not X_list:
        raise ValueError(f"No valid windows for {period}")
    return X_list, meta_list

def construct_complex(X):
    constructor = simplicial_complex_mvts(X, I_SYMBOLS, SPARSITY)
    simplices = constructor.create_simplicial_complex()
    sc = convert_to_scomplex_format(simplices, max_dim=MAX_DIM)
    for key in ["n0", "n1", "n2"]:
        sc[key] = int(sc[key])
    if sc["n0"] < 2 or sc["n1"] < 1:
        raise ValueError(f"Degenerate complex: n0={sc['n0']}, n1={sc['n1']}")
    return sc

def build_hodge_l1(sc):
    n0, n1, n2 = int(sc["n0"]), int(sc["n1"]), int(sc["n2"])
    edges = np.asarray(sc["edges"], dtype=int).reshape((-1, 2)) if n1 else np.zeros((0, 2))
    faces = np.asarray(sc["faces"], dtype=int).reshape((-1, 3)) if n2 else np.zeros((0, 3))

    edge_lookup = {}
    r1, c1, d1 = [], [], []
    for e_idx, edge in enumerate(edges):
        u, v = sorted(map(int, edge))
        edge_lookup[(u, v)] = e_idx
        r1.extend([u, v])
        c1.extend([e_idx, e_idx])
        d1.extend([-1.0, 1.0])
    B1 = coo_matrix((d1, (r1, c1)), shape=(n0, n1)).tocsr()

    r2, c2, d2 = [], [], []
    for t_idx, face in enumerate(faces):
        i, j, k = sorted(map(int, face))
        for edge_key, sign in [((j, k), 1.0), ((i, k), -1.0), ((i, j), 1.0)]:
            r2.append(edge_lookup[edge_key])
            c2.append(t_idx)
            d2.append(sign)
    B2 = coo_matrix((d2, (r2, c2)), shape=(n1, n2)).tocsr()

    return as_dense_symmetric(B1.T @ B1 + B2 @ B2.T)

def build_multiorder_laplacian(sc):
    L01 = as_dense_symmetric(scomplex.XO_laplacian(sc, 0, 1))
    L02 = as_dense_symmetric(scomplex.XO_laplacian(sc, 0, 2))
    deg01 = float(np.mean(np.diag(L01)))
    deg02 = float(np.mean(np.diag(L02)))

    if not np.isfinite(deg01) or deg01 < 1e-12:
        w01 = 0.0
    else:
        w01 = MULTIORDER_WEIGHTS["01"] / deg01
    if not np.isfinite(deg02) or deg02 < 1e-12:
        w02 = 0.0
    else:
        w02 = MULTIORDER_WEIGHTS["02"] / deg02

    return as_dense_symmetric(w01 * L01 + w02 * L02)

def build_operator_matrix(sc, op_name):
    if op_name == "cross_01":
        M = as_dense_symmetric(scomplex.XO_laplacian(sc, 0, 1))
        return M, 0, 1, "vertex_space", "cross_order"
    if op_name == "multiorder_node":
        M = build_multiorder_laplacian(sc)
        return M, 0, "1+2", "vertex_space", "multiorder"
    if op_name == "cross_12":
        M = as_dense_symmetric(scomplex.XO_laplacian(sc, 1, 2))
        return M, 1, 2, "edge_space", "cross_order"
    if op_name == "hodge_1":
        M = build_hodge_l1(sc)
        return M, 1, "0+2", "edge_space", "hodge"
    raise KeyError(f"Unknown operator: {op_name}")

def entropic_susceptibility(eigenvalues, tau_grid):
    D = np.abs(np.asarray(eigenvalues, dtype=float))
    S = np.empty(tau_grid.size, dtype=float)
    for i, tau in enumerate(tau_grid):
        log_mass = -tau * D
        log_norm = logsumexp(log_mass)
        if not np.isfinite(log_norm):
            S[i] = np.nan
            continue
        mu = np.exp(log_mass - log_norm)
        mu = mu[mu > 0]
        S[i] = -np.sum(mu * np.log(mu))
    C = -(np.diff(S) / np.diff(np.log(tau_grid)))
    C[np.abs(C) < C_FLOOR] = 0.0
    return C, tau_grid[:-1]

def compute_sip(tau, C, eps=SIP_EPS):
    tau = np.asarray(tau, dtype=float)
    C = np.asarray(C, dtype=float)
    valid = np.isfinite(tau) & np.isfinite(C) & (tau > 0) & (C > C_FLOOR)
    tau, C = tau[valid], C[valid]
    if tau.size < 3:
        return {"SIP": np.nan, "sip_n_plateaus": 0,
                "sip_plateau_start_tau": np.nan, "sip_plateau_end_tau": np.nan,
                "sip_n_valid_tau": int(tau.size)}

    order = np.argsort(tau)
    tau, C = tau[order], C[order]
    log_tau = np.log(tau)
    log_C = np.log(C)

    n = log_C.size
    best = 0.0
    best_s, best_e = np.nan, np.nan
    n_plateaus = 0

    j = 0
    for i in range(n):
        if j < i:
            j = i
        while j + 1 < n and (max(log_C[i:j + 2]) - min(log_C[i:j + 2])) < 2 * eps:
            j += 1
        if j - i >= 2:
            span = log_tau[j] - log_tau[i]
            if span > best:
                best = span
                best_s, best_e = log_tau[i], log_tau[j]
                n_plateaus = 1
            elif abs(span - best) < 1e-12:
                n_plateaus += 1

    return {
        "SIP": float(best),
        "sip_n_plateaus": int(n_plateaus),
        "sip_plateau_start_tau": float(np.exp(best_s)) if np.isfinite(best_s) else np.nan,
        "sip_plateau_end_tau": float(np.exp(best_e)) if np.isfinite(best_e) else np.nan,
        "sip_n_valid_tau": int(tau.size),
    }

def curve_summary(tau, C):
    valid = np.isfinite(C) & (C > C_FLOOR)
    if not np.any(valid):
        return {"peak_tau": np.nan, "peak_C": np.nan, "C_area": np.nan, "C_median": np.nan}
    idx = int(np.argmax(np.where(valid, C, -np.inf)))
    try:
        area = float(np.trapz(C[valid], np.log(tau[valid])))
    except Exception:
        area = float(np.trapezoid(C[valid], np.log(tau[valid])))
    return {
        "peak_tau": float(tau[idx]),
        "peak_C": float(C[idx]),
        "C_area": area,
        "C_median": float(np.median(C[valid])),
    }

def eigendecompose(M):
    D, U = np.linalg.eigh(M)
    lambda_min_raw = float(D.min())
    lambda_max_raw = float(D.max())
    negative_count = int(np.sum(D < -1e-8))
    D[np.abs(D) < EPS_EIG] = 0.0
    zero_count = int(np.sum(D == 0.0))
    return D, U, {
        "lambda_min_raw": lambda_min_raw,
        "lambda_max_raw": lambda_max_raw,
        "negative_count": negative_count,
        "zero_count": zero_count,
        "matrix_dim": int(M.shape[0]),
    }

def select_tau_from_dimension(sc, D, U, diff_order, int_order, dim_key, tau_grid):
    N_tau = np.full(len(tau_grid), np.nan, dtype=float)
    n_fail = 0
    for i, tau in enumerate(tau_grid):
        try:
            new_sc, _, _ = renormalize_single_step(sc, float(tau), diff_order, int_order, D=D, U=U, VERBOSE=False)
            N_tau[i] = float(new_sc[dim_key])
        except Exception:
            n_fail += 1

    valid = np.isfinite(N_tau)
    tau_star = np.nan
    status = "insufficient_valid_tau"
    if valid.sum() >= 3:
        tau_v = tau_grid[valid]
        n_v = N_tau[valid]
        dN = np.gradient(n_v, np.log10(tau_v))
        idx = int(np.argmin(dN))
        tau_star = float(tau_v[idx])
        status = "selected" if 0 < idx < len(tau_v) - 1 else "selected_at_grid_boundary"
    return tau_star, N_tau, status, n_fail

def analyse_window(sc, meta, detailed_rg=False):
    sample_id = sample_id_from_meta(meta)
    unit_id = unit_id_from_meta(meta)

    spectral_rows, summary_rows, diag_rows = [], [], []
    rg_curve_rows, rg_summary_rows, failure_rows = [], [], []

    for op_name in OPERATOR_ORDER:
        try:
            M, diff_order, int_order, state_space, op_type = build_operator_matrix(sc, op_name)
            D, U, eig_info = eigendecompose(M)

            C, tau_C = entropic_susceptibility(D, TAU_SPECTRAL)
            cs = curve_summary(tau_C, C)
            sip = compute_sip(tau_C, C, eps=SIP_EPS)

            base = {
                **meta,
                "sample_id": sample_id,
                "unit_id": unit_id,
                "operator": op_name,
                "operator_type": op_type,
                "diff_order": diff_order if isinstance(diff_order, int) else -1,
                "int_order": int_order if isinstance(int_order, int) else -1,
                "k": diff_order if isinstance(diff_order, int) else -1,
                "m": int_order if isinstance(int_order, int) else -1,
                "state_space": state_space,
                "n0": int(sc["n0"]),
                "n1": int(sc["n1"]),
                "n2": int(sc["n2"]),
                **eig_info,
                **cs,
                **sip,
            }

            diag_rows.append({
                **base,
                "spectral_status": "ok",
            })

            summary_rows.append(base)

            for tau, c in zip(tau_C, C):
                spectral_rows.append({
                    "sample_id": sample_id,
                    "unit_id": unit_id,
                    "patient": meta["patient"],
                    "seizure": meta["seizure"],
                    "band": meta["band"],
                    "period": meta["period"],
                    "window_idx": meta["window_idx"],
                    "operator": op_name,
                    "state_space": state_space,
                    "tau": float(tau),
                    "C": float(c),
                })

            if detailed_rg and op_name in RG_OPERATORS:
                dim_key = "n0" if state_space == "vertex_space" else "n1"
                sc_cur = sc
                eig_cur = {"D": D, "U": U}
                for step in range(N_RG_STEPS + 1):
                    if step > 0:
                        try:
                            M, diff_order, int_order, state_space, op_type = build_operator_matrix(sc_cur, op_name)
                            Dc, Uc, _ = eigendecompose(M)
                            eig_cur = {"D": Dc, "U": Uc}
                        except Exception:
                            break

                    tau_star, N_tau, tau_status, n_fail = select_tau_from_dimension(
                        sc_cur, eig_cur["D"], eig_cur["U"],
                        diff_order if isinstance(diff_order, int) else 0,
                        int_order if isinstance(int_order, int) else 1,
                        dim_key, TAU_COARSE,
                    )

                    for tau, nv in zip(TAU_COARSE, N_tau):
                        rg_curve_rows.append({
                            "sample_id": sample_id,
                            "unit_id": unit_id,
                            "patient": meta["patient"],
                            "seizure": meta["seizure"],
                            "band": meta["band"],
                            "period": meta["period"],
                            "window_idx": meta["window_idx"],
                            "operator": op_name,
                            "rg_step": step,
                            "tau": float(tau),
                            "N_after_one_step": float(nv) if np.isfinite(nv) else np.nan,
                        })

                    rg_summary_rows.append({
                        "sample_id": sample_id,
                        "unit_id": unit_id,
                        "patient": meta["patient"],
                        "seizure": meta["seizure"],
                        "band": meta["band"],
                        "period": meta["period"],
                        "window_idx": meta["window_idx"],
                        "operator": op_name,
                        "rg_step": step,
                        "n0": int(sc_cur["n0"]),
                        "n1": int(sc_cur["n1"]),
                        "n2": int(sc_cur["n2"]),
                        "matrix_dim": int(eig_cur["D"].size),
                        "tau_star": tau_star,
                        "tau_status": tau_status,
                        "n_scan_failures": int(n_fail),
                    })

                    if step == N_RG_STEPS or not np.isfinite(tau_star):
                        break
                    try:
                        sc_next, _, _ = renormalize_single_step(
                            sc_cur, tau_star,
                            diff_order if isinstance(diff_order, int) else 0,
                            int_order if isinstance(int_order, int) else 1,
                            D=eig_cur["D"], U=eig_cur["U"], VERBOSE=False,
                        )
                        if int(sc_next["n0"]) >= int(sc_cur["n0"]):
                            break
                        sc_cur = sc_next
                    except Exception:
                        break

        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            failure_rows.append({
                "sample_id": sample_id, "unit_id": unit_id,
                "patient": meta["patient"], "seizure": meta["seizure"],
                "band": meta["band"], "period": meta["period"],
                "window_idx": meta["window_idx"], "operator": op_name,
                "stage": "operator", "error": msg,
            })
            diag_rows.append({
                **meta, "sample_id": sample_id, "unit_id": unit_id,
                "operator": op_name, "spectral_status": "failed", "error": msg,
            })

    return spectral_rows, summary_rows, diag_rows, rg_curve_rows, rg_summary_rows, failure_rows

def process_unit(case_info, band, period, detailed_cases, data_dir):
    """
    Process one (patient, seizure, band, period) unit.
    data_dir is passed explicitly so the ProcessPoolExecutor can pick it up
    across spawn-based workers (Windows default).
    """
    results = {
        "spectral": [], "summary": [], "diag": [],
        "rg_curve": [], "rg_summary": [], "failure": [],
    }
    unit_id = (
        f"P{int(case_info['patient']):03d}_SZ{int(case_info['seizure']):02d}_"
        f"{band}_{period}"
    )
    try:
        X_list, meta_list = load_period_windows(data_dir, case_info, band, period, N_WINDOWS)
    except Exception as exc:
        results["failure"].append({
            "sample_id": np.nan, "unit_id": unit_id,
            "patient": case_info["patient"], "seizure": case_info["seizure"],
            "band": band, "period": period, "window_idx": np.nan,
            "operator": np.nan, "stage": "load_data",
            "error": f"{type(exc).__name__}: {exc}",
        })
        return results

    detailed = (int(case_info["patient"]), int(case_info["seizure"]), period) in detailed_cases

    for X, meta in zip(X_list, meta_list):
        try:
            sc = construct_complex(X)
            outs = analyse_window(sc, meta, detailed_rg=detailed)
            results["spectral"].extend(outs[0])
            results["summary"].extend(outs[1])
            results["diag"].extend(outs[2])
            results["rg_curve"].extend(outs[3])
            results["rg_summary"].extend(outs[4])
            results["failure"].extend(outs[5])
        except Exception as exc:
            results["failure"].append({
                "patient": meta["patient"], "seizure": meta["seizure"],
                "band": meta["band"], "period": meta["period"],
                "window_idx": meta["window_idx"], "sample_id": sample_id_from_meta(meta),
                "unit_id": unit_id_from_meta(meta), "operator": np.nan,
                "stage": "window_or_complex",
                "error": f"{type(exc).__name__}: {exc}",
            })
    return results

def save_csv(rows, path, columns=None):
    df = pd.DataFrame(rows)
    if columns is not None:
        for c in columns:
            if c not in df.columns:
                df[c] = np.nan
        df = df[columns]
    df.to_csv(path, index=False)
    print(f"[saved] {path} ({len(df)} rows)")
    return df

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--excel", default=DEFAULT_EXCEL_PATH)
    parser.add_argument("--sheet", default=DEFAULT_EXCEL_SHEET)
    parser.add_argument("--out-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--no-rg", action="store_true", help="Force-disable RG")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    detailed_cases = set()
    if not args.no_rg:
        detailed_cases = {(int(p), int(s), pn) for p, s, pn in DETAILED_RG_CASES}

    print(f"[info] loading manifest: {args.excel} [{args.sheet}]")
    manifest = load_manifest(args.excel, args.sheet)
    print(f"[info] {len(manifest)} seizure rows")

    # quick sanity check on the data directory
    print(f"[info] data dir: {args.data_dir}")
    if not os.path.isdir(args.data_dir):
        print(f"[WARN] data dir does not exist: {args.data_dir}")

    tasks = []
    for row in manifest.itertuples(index=False):
        case = {
            "patient": int(row.patient), "seizure": int(row.seizure),
            "Pre": int(row.Pre), "Episode": int(row.Episode),
            "End": int(row.End), "fs": int(row.fs),
        }
        for band in BANDS:
            for period in PERIODS:
                tasks.append((case, band, period))

    print(f"[info] {len(tasks)} units. workers={args.workers}")

    agg = {
        "spectral": [], "summary": [], "diag": [],
        "rg_curve": [], "rg_summary": [], "failure": [],
    }
    t0 = time.time()

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {
            ex.submit(process_unit, case, band, period, detailed_cases, args.data_dir):
                (case, band, period)
            for case, band, period in tasks
        }
        for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            case, band, period = futures[fut]
            tag = f"P{case['patient']:03d}_SZ{case['seizure']:02d}_{band}_{period}"
            try:
                res = fut.result()
                for k in agg:
                    agg[k].extend(res[k])
                n_rows = len(res["summary"])
                n_fail = len(res["failure"])
                if n_fail:
                    first_err = res["failure"][0].get("error", "?")
                    print(f"[{i}/{len(tasks)}] {tag} FAILED "
                          f"(operators={n_rows}, failures={n_fail}): {first_err}")
                else:
                    print(f"[{i}/{len(tasks)}] {tag} ok "
                          f"(operators={n_rows}, failures=0)")
            except Exception as exc:
                print(f"[{i}/{len(tasks)}] {tag} CRASHED: {exc}")
                agg["failure"].append({
                    "sample_id": np.nan,
                    "unit_id": f"P{case['patient']:03d}_SZ{case['seizure']:02d}_{band}_{period}",
                    "patient": case["patient"], "seizure": case["seizure"],
                    "band": band, "period": period,
                    "window_idx": np.nan, "operator": np.nan,
                    "stage": "process_unit",
                    "error": f"{type(exc).__name__}: {exc}",
                })

    summary_columns = [
        "sample_id", "unit_id", "patient", "seizure", "band", "period", "window_idx",
        "fs", "file", "start_sample", "end_sample", "start_sec_rel_pre", "end_sec_rel_pre",
        "operator", "operator_type", "k", "m", "state_space",
        "n0", "n1", "n2", "matrix_dim", "zero_count", "negative_count",
        "lambda_min_raw", "lambda_max_raw",
        "peak_tau", "peak_C", "C_area", "C_median",
        "SIP", "sip_n_plateaus", "sip_plateau_start_tau", "sip_plateau_end_tau", "sip_n_valid_tau",
    ]
    failure_columns = [
        "sample_id", "unit_id", "patient", "seizure", "band", "period",
        "window_idx", "operator", "stage", "error",
    ]

    save_csv(agg["diag"], os.path.join(args.out_dir, "operator_diagnostics.csv"))
    save_csv(agg["failure"], os.path.join(args.out_dir, "failures.csv"), failure_columns)

    # Fail loudly instead of silently producing an empty summary.
    if not agg["summary"]:
        first_err = agg["failure"][0]["error"] if agg["failure"] else "unknown"
        raise RuntimeError(
            "spectral_summary is empty. See failures.csv. "
            f"First failure: {first_err}"
        )

    save_csv(agg["summary"], os.path.join(args.out_dir, "spectral_summary.csv"), summary_columns)

    if agg["rg_summary"]:
        save_csv(agg["rg_summary"], os.path.join(args.out_dir, "rg_summary.csv"))
        save_csv(agg["rg_curve"], os.path.join(args.out_dir, "rg_curves.csv"))
    else:
        print("[info] no RG rows (DETAILED_RG_CASES empty or RG disabled).")

    if agg["spectral"]:
        sc_df = pd.DataFrame(agg["spectral"])
        sc_df = sc_df[[
            "sample_id", "unit_id", "patient", "seizure", "band", "period",
            "window_idx", "operator", "state_space", "tau", "C",
        ]]
        path = os.path.join(args.out_dir, "spectral_curves.csv")
        sc_df.to_csv(path, index=False)
        print(f"[saved] {path} ({len(sc_df)} rows)")

    config = {
        "data_dir": args.data_dir,
        "excel": args.excel,
        "sheet": args.sheet,
        "out_dir": args.out_dir,
        "bands": BANDS,
        "band_window_sec": BAND_WINDOW_SEC,
        "periods": PERIODS,
        "post_duration_sec": POST_DURATION_SEC,
        "n_windows": N_WINDOWS,
        "i_symbols": I_SYMBOLS,
        "sparsity": SPARSITY,
        "max_dim": MAX_DIM,
        "tau_min_exp": TAU_MIN_EXP,
        "tau_max_exp": TAU_MAX_EXP,
        "n_tau_spectral": N_TAU_SPECTRAL,
        "sip_eps": SIP_EPS,
        "multiorder_weights": MULTIORDER_WEIGHTS,
        "detailed_rg_cases": DETAILED_RG_CASES,
        "rg_operators": RG_OPERATORS,
        "n_rg_steps": N_RG_STEPS,
        "elapsed_min": (time.time() - t0) / 60.0,
    }
    with open(os.path.join(args.out_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"[done] {config['elapsed_min']:.2f} min")

if __name__ == "__main__":
    main()