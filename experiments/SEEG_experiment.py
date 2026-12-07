from __future__ import annotations
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import csv
import gzip
import json
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import hilbert
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
from core.construct_simplicial_complexes import simplicial_complex_mvts
from core.utils import load_data_mat
from core.renormalize import renormalize_single_step
from core import scomplex

DATA_DIR = r"../data/SEEG/processed_data/ictal_multichannel"
CHANNEL_XLS = r"../data/SEEG/Patient_Channel_Information.xlsx"
CHANNEL_SHEET = "Sheet1"
INFO_XLS = r"../data/SEEG/Patient_Information_Table.xlsx"
INFO_SHEET = "ictal"
OUT_DIR = r"../results/supernode_multiscale_analysis"
RUN_MODE = "all"
PILOT_CASES = [(8, 1)]
BANDS = ["Gamma", "HFO"]
BAND_CONFIG = {"Gamma": {"win_L": 1.0}, "HFO": {"win_L": 0.5}}
SPARSITY = 0.6
I_SPDPE = 20
MAX_DIM = 2
N_WINDOWS_PER_STAGE = 10
POST_LEN = 20.0
DATA_TIME_ORIGIN = "pre_aligned"
INPUT_IS_PHASE = False
LAPS = {"01": (0, 1), "12": (1, 2)}
N_RG_STEPS = 3
TAU_GRID = np.logspace(-3, 3, 100)
MIN_VALID_TAU_FRACTION = 0.80
N_SURROGATE = 1000
MIN_UNIQUE_PERMUTATIONS_FOR_P = 20
NULL_SCHEMES = ["global", "within_electrode"]
BASE_SEED = 42
N_JOBS = 4
SAVE_ALL_TAU_CURVES = True
SAVE_LINEAGE = True
SAVE_SUPERNODE_COMPOSITION = True
SAVE_NULL_DRAWS_FOR_PILOT = False
NULL_DRAW_CASES = {(8, 1)}
ZONE_LABELS = ["EZ", "PZ", "NIZ"]
ZONE_TO_CODE = {z: i for i, z in enumerate(ZONE_LABELS)}
EXPECTED_N_SEIZURES = 50
CHANNEL_REQUIRED = ["Patient", "Channel", "Original_Channel", "Electrode", "Contact", "ROI", "Zone"]
EVENT_REQUIRED = ["Pxxx", "SZxx", "Pre", "Episode", "End", "fs"]


class GzipCSVWriter:
    def __init__(self, path: str, fieldnames: List[str]):
        self.path = str(path)
        self.fieldnames = list(fieldnames)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.handle = gzip.open(self.path, "wt", encoding="utf-8", newline="", compresslevel=5)
        self.writer = csv.DictWriter(self.handle, fieldnames=self.fieldnames, extrasaction="ignore")
        self.writer.writeheader()

    def writerows(self, rows: List[Dict[str, Any]]):
        if rows:
            self.writer.writerows(rows)

    def close(self):
        if self.handle is not None:
            self.handle.close()
            self.handle = None


def jsonable(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def write_json(path: str, obj: Dict[str, Any]):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=jsonable)


def load_channel_table() -> pd.DataFrame:
    df = pd.read_excel(CHANNEL_XLS, sheet_name=CHANNEL_SHEET)
    missing = [c for c in CHANNEL_REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Channel table missing columns: {missing}")
    df = df[CHANNEL_REQUIRED].copy()
    if df[CHANNEL_REQUIRED].isna().any().any():
        raise ValueError("Missing values found in channel table.")
    for c in ["Patient", "Channel", "Original_Channel", "Contact"]:
        df[c] = pd.to_numeric(df[c], errors="raise").astype(int)
    for c in ["Electrode", "ROI", "Zone"]:
        df[c] = df[c].astype(str).str.strip()
    df["Zone"] = df["Zone"].str.upper()
    for c in ["Electrode", "ROI", "Zone"]:
        if df[c].eq("").any() or df[c].str.lower().eq("nan").any():
            raise ValueError(f"Missing/empty entries in channel column {c}.")
    if df.duplicated(["Patient", "Channel"]).any():
        raise ValueError("Duplicate Patient + Channel entries.")
    invalid = set(df["Zone"]) - set(ZONE_LABELS)
    if invalid:
        raise ValueError(f"Unexpected Zone labels: {sorted(invalid)}")
    for pid, sub in df.groupby("Patient"):
        sub = sub.sort_values("Channel")
        expected = np.arange(1, len(sub) + 1)
        if not np.array_equal(sub["Channel"].to_numpy(), expected):
            raise ValueError(f"P{pid:03d}: Channel must be continuous 1..N.")
    return df.sort_values(["Patient", "Channel"]).reset_index(drop=True)


def load_event_table() -> pd.DataFrame:
    df = pd.read_excel(INFO_XLS, sheet_name=INFO_SHEET)
    missing = [c for c in EVENT_REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Event table missing columns: {missing}")
    df["Pxxx"] = df["Pxxx"].ffill()
    df["fs"] = df["fs"].ffill()
    df["patient"] = df["Pxxx"].astype(str).str.extract(r"P?(\d+)", expand=False)
    df["seizure"] = df["SZxx"].astype(str).str.extract(r"SZ?(\d+)", expand=False)
    df = df.dropna(subset=["patient", "seizure", "Pre", "Episode", "End", "fs"]).copy()
    for c in ["patient", "seizure", "Pre", "Episode", "End", "fs"]:
        df[c] = pd.to_numeric(df[c], errors="raise").astype(int)
    df = df[["patient", "seizure", "Pre", "Episode", "End", "fs"]]
    df = df.sort_values(["patient", "seizure"]).reset_index(drop=True)
    if df.duplicated(["patient", "seizure"]).any():
        raise ValueError("Duplicate patient-seizure annotations.")
    if not ((df["Pre"] < df["Episode"]) & (df["Episode"] < df["End"])).all():
        raise ValueError("Invalid Pre/Episode/End ordering.")
    if (df["fs"] <= 0).any():
        raise ValueError("Non-positive sampling frequency.")
    return df


def validate_tables(channel_df: pd.DataFrame, event_df: pd.DataFrame) -> pd.DataFrame:
    missing_patients = set(event_df.patient) - set(channel_df.Patient)
    if missing_patients:
        raise ValueError(f"No channel table for patients: {sorted(missing_patients)}")
    rows = []
    for pid, sub in channel_df.groupby("Patient"):
        zones = sub["Zone"].value_counts().to_dict()
        rows.append({
            "patient": int(pid),
            "n_channels": int(len(sub)),
            "n_EZ": int(zones.get("EZ", 0)),
            "n_PZ": int(zones.get("PZ", 0)),
            "n_NIZ": int(zones.get("NIZ", 0)),
            "n_electrodes": int(sub["Electrode"].nunique()),
            "n_ROI": int(sub["ROI"].nunique()),
            "n_seizures_in_event_table": int((event_df.patient == pid).sum()),
        })
    return pd.DataFrame(rows)


def select_events(event_df: pd.DataFrame) -> pd.DataFrame:
    if RUN_MODE == "all":
        selected = event_df.copy()
    elif RUN_MODE == "pilot":
        wanted = {(int(p), int(s)) for p, s in PILOT_CASES}
        selected = event_df[event_df.apply(lambda r: (int(r.patient), int(r.seizure)) in wanted, axis=1)].copy()
        found = set(zip(selected.patient, selected.seizure))
        missing = wanted - found
        if missing:
            print(f"[WARNING] Pilot cases not found: {sorted(missing)}")
    else:
        raise ValueError("RUN_MODE must be pilot or all.")
    if selected.empty:
        raise ValueError("No seizure events selected.")
    return selected.reset_index(drop=True)


def patient_channel_table(channel_df: pd.DataFrame, pid: int) -> pd.DataFrame:
    sub = channel_df[channel_df.Patient == pid].sort_values("Channel").reset_index(drop=True)
    if sub.empty:
        raise ValueError(f"P{pid:03d}: no channel records.")
    expected = np.arange(1, len(sub) + 1)
    if not np.array_equal(sub.Channel.to_numpy(), expected):
        raise ValueError(f"P{pid:03d}: invalid Channel ordering.")
    return sub


def ensure_channel_first(data: np.ndarray, n_channels: int) -> np.ndarray:
    data = np.asarray(data, dtype=float)
    if data.ndim != 2:
        raise ValueError(f"Expected channels x samples; got {data.shape}.")
    if data.shape[0] == n_channels:
        return data
    if data.shape[1] == n_channels:
        return data.T
    raise ValueError(f"MAT shape {data.shape} does not match {n_channels} channels.")


def extract_phase_full_recording(data: np.ndarray) -> np.ndarray:
    if INPUT_IS_PHASE:
        return np.asarray(data, dtype=float)
    data = np.nan_to_num(np.asarray(data, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    analytic = hilbert(data, axis=1)
    return np.angle(analytic)


def stage_intervals(row, total_sec: float) -> Dict[str, Tuple[float, float]]:
    pre = float(row.Pre)
    episode = float(row.Episode)
    end = float(row.End)
    if DATA_TIME_ORIGIN == "pre_aligned":
        t_pre, t_episode, t_end = 0.0, episode - pre, end - pre
    elif DATA_TIME_ORIGIN == "recording_start":
        t_pre, t_episode, t_end = pre, episode, end
    else:
        raise ValueError("DATA_TIME_ORIGIN must be pre_aligned or recording_start.")
    post_end = min(float(total_sec), t_end + POST_LEN)
    return {"Pre": (t_pre, t_episode), "Ictal": (t_episode, t_end), "Post": (t_end, post_end)}


def sample_stage_window_starts(start: float, end: float, win_len: float, n_windows: int):
    latest = end - win_len
    if latest < start - 1e-9:
        return []
    if n_windows <= 1:
        return [float(start)]
    values = np.linspace(start, latest, n_windows)
    return [float(x) for x in np.unique(np.round(values, 6))]


def get_windows(phase_data: np.ndarray, row, band: str) -> List[Dict[str, Any]]:
    fs = int(row.fs)
    total_sec = phase_data.shape[1] / fs
    intervals = stage_intervals(row, total_sec)
    win_len = float(BAND_CONFIG[band]["win_L"])
    n_samples = int(round(win_len * fs))
    windows = []
    for stage in ["Pre", "Ictal", "Post"]:
        start, end = intervals[stage]
        starts = sample_stage_window_starts(start, end, win_len, N_WINDOWS_PER_STAGE)
        for window_idx, t_start in enumerate(starts):
            i1 = int(round(t_start * fs))
            i2 = i1 + n_samples
            if i1 < 0 or i2 > phase_data.shape[1]:
                continue
            x = phase_data[:, i1:i2]
            if x.shape[1] != n_samples:
                continue
            t_rel_pre = t_start if DATA_TIME_ORIGIN == "pre_aligned" else t_start - float(row.Pre)
            windows.append({
                "stage": stage,
                "window_idx": int(window_idx),
                "t_start": float(t_start),
                "t_rel_pre": float(t_rel_pre),
                "X": x,
            })
    return windows


def construct_complex(x: np.ndarray, expected_n_channels: int) -> dict:
    builder = simplicial_complex_mvts(x, I_SPDPE, SPARSITY, n_jobs=1)
    sc = builder.to_scomplex_format(max_dim=MAX_DIM)
    if int(sc["n0"]) != int(expected_n_channels):
        raise ValueError(f"Complex n0={sc['n0']} but channel table has {expected_n_channels}.")
    for key in ["n0", "n1", "n2"]:
        if key not in sc:
            raise KeyError(f"Simplicial complex missing '{key}'.")
    return sc


def select_tau_and_coarse_grain(sc: dict, lap: str):
    k, m = LAPS[lap]
    L = scomplex.XO_laplacian(sc, k=k, l=m)
    if L is None or L.shape[0] == 0:
        raise ValueError(f"Empty Lx({k},{m}) matrix.")
    D, U = np.linalg.eigh(L)
    N_tau = np.full(len(TAU_GRID), np.nan, dtype=float)
    for j, tau in enumerate(TAU_GRID):
        try:
            test_sc, _, _ = renormalize_single_step(sc, float(tau), k, m, D=D, U=U, VERBOSE=False)
            N_tau[j] = float(test_sc["n0"])
        except Exception:
            N_tau[j] = np.nan
    valid = np.isfinite(N_tau)
    valid_fraction = float(valid.mean())
    if valid.sum() < 5:
        raise RuntimeError(f"Only {valid.sum()} valid tau values.")
    if valid_fraction < MIN_VALID_TAU_FRACTION:
        raise RuntimeError(f"Valid tau fraction too low: {valid_fraction:.3f}.")
    tau_valid = TAU_GRID[valid]
    n_valid = N_tau[valid]
    dN_valid = np.gradient(n_valid, np.log10(tau_valid))
    idx = int(np.argmin(dN_valid))
    tau_star = float(tau_valid[idx])
    boundary = bool(idx == 0 or idx == len(tau_valid) - 1)
    new_sc, mapnodes, clusters = renormalize_single_step(sc, tau_star, k, m, D=D, U=U, VERBOSE=False)
    mapnodes = np.asarray(mapnodes, dtype=int)
    if mapnodes.ndim != 1 or len(mapnodes) != int(sc["n0"]):
        raise RuntimeError(f"mapnodes must map {sc['n0']} vertices; got {mapnodes.shape}.")
    if mapnodes.size == 0 or mapnodes.min() < 0 or mapnodes.max() >= int(new_sc["n0"]):
        raise RuntimeError("mapnodes contains invalid supernode indices.")
    if len(np.unique(mapnodes)) != int(new_sc["n0"]):
        raise RuntimeError("Unique mapnodes count != new_sc['n0'].")
    dN_full = np.full(len(TAU_GRID), np.nan, dtype=float)
    dN_full[valid] = dN_valid
    scan = {
        "N_tau": N_tau,
        "dN": dN_full,
        "valid_fraction": valid_fraction,
        "n_valid_tau": int(valid.sum()),
        "boundary": boundary,
        "min_derivative": float(dN_valid[idx]),
        "tau_star_index_valid": idx,
    }
    return tau_star, new_sc, mapnodes, scan


def run_rg_lineage(sc_original: dict, lap: str):
    sc_current = sc_original
    n_original = int(sc_original["n0"])
    original_to_current = np.arange(n_original, dtype=int)
    levels = [{"rg_step": 0, "sc": sc_current, "assignment": original_to_current.copy()}]
    transitions = []
    tau_scans = []
    termination = "max_steps_reached"
    for step in range(N_RG_STEPS):
        if int(sc_current["n0"]) <= 1:
            termination = "single_vertex"
            break
        n_before = int(sc_current["n0"])
        tau_star, sc_next, mapnodes, scan = select_tau_and_coarse_grain(sc_current, lap)
        n_after = int(sc_next["n0"])
        trans = {
            "rg_level": int(step),
            "tau_star": tau_star,
            "n0_before": n_before,
            "n0_after": n_after,
            "n0_ratio": n_after / n_before if n_before else np.nan,
            "valid_tau_fraction": scan["valid_fraction"],
            "n_valid_tau": scan["n_valid_tau"],
            "tau_boundary": scan["boundary"],
            "min_dN_dlog10tau": scan["min_derivative"],
            "transition_status": "ok",
        }
        transitions.append(trans)
        tau_scans.append({"rg_level": int(step), "tau_star": tau_star, "N_tau": scan["N_tau"], "dN": scan["dN"]})
        if n_after > n_before:
            raise RuntimeError("Renormalization increased vertex count.")
        if n_after >= n_before:
            termination = "no_vertex_reduction"
            transitions[-1]["transition_status"] = "no_vertex_reduction"
            break
        original_to_current = mapnodes[original_to_current]
        sc_current = sc_next
        levels.append({"rg_step": int(step + 1), "sc": sc_current, "assignment": original_to_current.copy()})
        if n_after <= 1:
            termination = "single_vertex"
            break
    return {"levels": levels, "transitions": transitions, "tau_scans": tau_scans, "termination": termination}


def entropy_from_counts(counts: np.ndarray, n_categories: int) -> float:
    counts = np.asarray(counts, dtype=float)
    total = float(counts.sum())
    if total <= 0 or n_categories <= 1:
        return 0.0
    p = counts[counts > 0] / total
    return float(-np.sum(p * np.log(p)) / np.log(float(n_categories)))


def partition_matrix(assignment: np.ndarray):
    assignment = np.asarray(assignment, dtype=int)
    _, inverse = np.unique(assignment, return_inverse=True)
    n_nodes = len(assignment)
    n_clusters = int(inverse.max()) + 1
    A = np.zeros((n_nodes, n_clusters), dtype=float)
    A[np.arange(n_nodes), inverse] = 1.0
    return A, inverse


def calculate_label_metrics(assignment: np.ndarray, label_matrix: np.ndarray, roi_codes: np.ndarray) -> Dict[str, np.ndarray]:
    assignment = np.asarray(assignment, dtype=int)
    labels = np.asarray(label_matrix, dtype=int)
    roi_codes = np.asarray(roi_codes, dtype=int)
    if labels.ndim != 2 or labels.shape[1] != len(assignment):
        raise ValueError("label_matrix must have shape (n_permutations, n_contacts).")
    B, n_nodes = labels.shape
    A, _ = partition_matrix(assignment)
    n_clusters = A.shape[1]
    counts = np.zeros((B, n_clusters, 3), dtype=float)
    for z in range(3):
        counts[:, :, z] = (labels == z).astype(float) @ A
    cluster_sizes = A.sum(axis=0)[None, :]
    zone_totals = np.stack([(labels == z).sum(axis=1) for z in range(3)], axis=1).astype(float)
    props = np.divide(counts, cluster_sizes[:, :, None], out=np.zeros_like(counts), where=cluster_sizes[:, :, None] > 0)
    logp = np.zeros_like(props)
    mask = props > 0
    logp[mask] = np.log(props[mask])
    H_zone_cluster = -np.sum(props * logp, axis=2) / np.log(3.0)
    n_roi = int(roi_codes.max()) + 1 if len(roi_codes) else 1
    R = np.eye(n_roi, dtype=float)[roi_codes]
    roi_counts = A.T @ R
    roi_totals = roi_counts.sum(axis=1)
    roi_props = np.divide(roi_counts, roi_totals[:, None], out=np.zeros_like(roi_counts), where=roi_totals[:, None] > 0)
    roi_logp = np.zeros_like(roi_props)
    roi_mask = roi_props > 0
    roi_logp[roi_mask] = np.log(roi_props[roi_mask])
    H_roi_cluster = -np.sum(roi_props * roi_logp, axis=1)
    if n_roi > 1:
        H_roi_cluster = H_roi_cluster / np.log(float(n_roi))
    else:
        H_roi_cluster = np.zeros(n_clusters, dtype=float)
    result: Dict[str, np.ndarray] = {}
    n_ez = zone_totals[:, 0]
    n_pz = zone_totals[:, 1]
    n_niz = zone_totals[:, 2]
    denom_ee = n_ez * (n_ez - 1.0) / 2.0
    denom_nn = n_niz * (n_niz - 1.0) / 2.0
    denom_ep = n_ez * n_pz
    denom_pn = n_pz * n_niz
    num_ee = np.sum(counts[:, :, 0] * (counts[:, :, 0] - 1.0) / 2.0, axis=1)
    num_nn = np.sum(counts[:, :, 2] * (counts[:, :, 2] - 1.0) / 2.0, axis=1)
    num_ep = np.sum(counts[:, :, 0] * counts[:, :, 1], axis=1)
    num_pn = np.sum(counts[:, :, 1] * counts[:, :, 2], axis=1)
    result["coassign_EE"] = np.divide(num_ee, denom_ee, out=np.full(B, np.nan), where=denom_ee > 0)
    result["coassign_EP"] = np.divide(num_ep, denom_ep, out=np.full(B, np.nan), where=denom_ep > 0)
    result["coassign_PN"] = np.divide(num_pn, denom_pn, out=np.full(B, np.nan), where=denom_pn > 0)
    result["coassign_NN"] = np.divide(num_nn, denom_nn, out=np.full(B, np.nan), where=denom_nn > 0)
    for z, zone in enumerate(ZONE_LABELS):
        nz = zone_totals[:, z]
        valid = nz > 0
        Kz = (counts[:, :, z] > 0).sum(axis=1).astype(float)
        result[f"zone_supernode_count_{zone}"] = Kz
        result[f"zone_supernode_fraction_{zone}"] = np.divide(Kz, nz, out=np.full(B, np.nan), where=valid)
        own_fraction = np.divide(counts[:, :, z], cluster_sizes, out=np.zeros((B, n_clusters), dtype=float), where=cluster_sizes > 0)
        purity_num = np.sum(counts[:, :, z] * own_fraction, axis=1)
        result[f"zone_purity_{zone}"] = np.divide(purity_num, nz, out=np.full(B, np.nan), where=valid)
        pure_num = np.sum(counts[:, :, z] * (counts[:, :, z] == cluster_sizes), axis=1)
        result[f"zone_pure_contact_fraction_{zone}"] = np.divide(pure_num, nz, out=np.full(B, np.nan), where=valid)
        zone_entropy_num = np.sum(counts[:, :, z] * H_zone_cluster, axis=1)
        result[f"zone_affiliation_entropy_{zone}"] = np.divide(zone_entropy_num, nz, out=np.full(B, np.nan), where=valid)
        roi_entropy_num = np.sum(counts[:, :, z] * H_roi_cluster[None, :], axis=1)
        result[f"zone_roi_affiliation_entropy_{zone}"] = np.divide(roi_entropy_num, nz, out=np.full(B, np.nan), where=valid)
    return result


PAIR_METRICS = ["coassign_EE", "coassign_EP", "coassign_PN", "coassign_NN"]
ZONE_METRICS = []
for _z in ZONE_LABELS:
    ZONE_METRICS.extend([
        f"zone_supernode_count_{_z}",
        f"zone_supernode_fraction_{_z}",
        f"zone_purity_{_z}",
        f"zone_pure_contact_fraction_{_z}",
        f"zone_affiliation_entropy_{_z}",
        f"zone_roi_affiliation_entropy_{_z}",
    ])
ALL_METRICS = PAIR_METRICS + ZONE_METRICS


def generate_label_permutations(zone_codes: np.ndarray, electrode_ids: np.ndarray, n_perm: int, rng: np.random.Generator, scheme: str):
    zone_codes = np.asarray(zone_codes, dtype=int)
    electrode_ids = np.asarray(electrode_ids)
    n = len(zone_codes)
    perms = np.empty((n_perm, n), dtype=np.int8)
    if scheme == "global":
        for b in range(n_perm):
            perms[b] = rng.permutation(zone_codes)
    elif scheme == "within_electrode":
        groups = [np.where(electrode_ids == e)[0] for e in np.unique(electrode_ids)]
        for b in range(n_perm):
            perms[b] = zone_codes
            for idx in groups:
                if len(idx) > 1:
                    perms[b, idx] = rng.permutation(zone_codes[idx])
    else:
        raise ValueError(f"Unknown null scheme: {scheme}")
    n_unique = int(np.unique(perms, axis=0).shape[0])
    return perms, n_unique


def summarize_null(observed: float, null_values: np.ndarray, n_unique_labelsets: int):
    vals = np.asarray(null_values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if not np.isfinite(observed) or len(vals) == 0:
        return {
            "null_mean": np.nan, "null_sd": np.nan,
            "null_q025": np.nan, "null_q975": np.nan,
            "p_upper": np.nan, "p_lower": np.nan, "p_two_sided": np.nan,
            "n_null_metric_unique": 0, "n_unique_label_permutations": n_unique_labelsets,
            "null_degenerate": True,
        }
    mu = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    n_unique_metric = int(np.unique(np.round(vals, 10)).size)
    usable = n_unique_labelsets >= MIN_UNIQUE_PERMUTATIONS_FOR_P
    if usable:
        p_upper = float((1 + np.sum(vals >= observed)) / (len(vals) + 1))
        p_lower = float((1 + np.sum(vals <= observed)) / (len(vals) + 1))
        p_two = float((1 + np.sum(np.abs(vals - mu) >= abs(observed - mu))) / (len(vals) + 1))
    else:
        p_upper = p_lower = p_two = np.nan
    return {
        "null_mean": mu, "null_sd": sd,
        "null_q025": float(np.quantile(vals, 0.025)),
        "null_q975": float(np.quantile(vals, 0.975)),
        "p_upper": p_upper, "p_lower": p_lower, "p_two_sided": p_two,
        "n_null_metric_unique": n_unique_metric,
        "n_unique_label_permutations": n_unique_labelsets,
        "null_degenerate": bool(not usable or n_unique_metric < 2),
    }


def composition_rows(meta, lap, rg_step, assignment, channel_df):
    assignment = np.asarray(assignment, dtype=int)
    rows = []
    members = []
    for sn in np.unique(assignment):
        idx = np.where(assignment == sn)[0]
        ch = channel_df.iloc[idx]
        zone_counts = ch.Zone.value_counts().to_dict()
        roi_counts = ch.ROI.value_counts().to_dict()
        n_members = len(idx)
        dominant_zone = max(ZONE_LABELS, key=lambda z: zone_counts.get(z, 0))
        purity = zone_counts.get(dominant_zone, 0) / n_members
        h_zone = entropy_from_counts(np.array([zone_counts.get(z, 0) for z in ZONE_LABELS]), 3)
        n_roi_patient = int(channel_df.ROI.nunique())
        h_roi = entropy_from_counts(np.array(list(roi_counts.values()), dtype=float), n_roi_patient)
        pure = len(zone_counts) == 1
        rows.append({
            **meta, "lap": lap, "rg_step": int(rg_step), "supernode_id": int(sn),
            "n_members": int(n_members), "n_EZ": int(zone_counts.get("EZ", 0)),
            "n_PZ": int(zone_counts.get("PZ", 0)), "n_NIZ": int(zone_counts.get("NIZ", 0)),
            "n_ROI": int(len(roi_counts)), "dominant_zone": dominant_zone,
            "zone_purity": float(purity), "zone_composition_entropy": float(h_zone),
            "roi_composition_entropy": float(h_roi),
            "zone_category": dominant_zone if pure else "Mixed",
            "zone_counts": json.dumps(zone_counts, ensure_ascii=False),
            "roi_counts": json.dumps(roi_counts, ensure_ascii=False),
        })
        for original_idx in idx:
            c = channel_df.iloc[original_idx]
            members.append({
                **meta, "lap": lap, "rg_step": int(rg_step),
                "Channel": int(c.Channel), "Original_Channel": int(c.Original_Channel),
                "Electrode": str(c.Electrode), "Contact": int(c.Contact),
                "ROI": str(c.ROI), "Zone": str(c.Zone),
                "supernode_id": int(sn), "supernode_size": int(n_members),
                "supernode_dominant_zone": dominant_zone,
                "supernode_zone_purity": float(purity),
                "supernode_zone_composition_entropy": float(h_zone),
                "supernode_roi_composition_entropy": float(h_roi),
                "supernode_zone_category": dominant_zone if pure else "Mixed",
                "is_zone_pure_supernode": bool(pure),
            })
    return rows, members


def contact_first_mixing(assignment_by_level, zone_codes):
    zone_codes = np.asarray(zone_codes, dtype=int)
    n = len(zone_codes)
    first = np.full(n, np.nan, dtype=float)
    max_level = max(assignment_by_level)
    for level in sorted(assignment_by_level):
        if level == 0:
            continue
        ass = np.asarray(assignment_by_level[level], dtype=int)
        _, inv = np.unique(ass, return_inverse=True)
        n_cl = int(inv.max()) + 1
        counts = np.zeros((n_cl, 3), dtype=int)
        for z in range(3):
            np.add.at(counts[:, z], inv[zone_codes == z], 1)
        cluster_mixed = (counts > 0).sum(axis=1) > 1
        contact_mixed = cluster_mixed[inv]
        newly = np.isnan(first) & contact_mixed
        first[newly] = float(level)
    censored = np.isnan(first)
    return first, censored, int(max_level)


def bootstrap_median_ci(values, n_boot=4000, seed=42):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    if len(x) == 1:
        return float(x[0]), float(x[0])
    rng = np.random.default_rng(seed)
    samples = rng.choice(x, size=(n_boot, len(x)), replace=True)
    boot = np.median(samples, axis=1)
    return float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def one_sample_wilcoxon_zero(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 3 or np.allclose(x, 0):
        return np.nan, int(len(x))
    try:
        return float(wilcoxon(x, np.zeros_like(x), alternative="two-sided", method="auto").pvalue), int(len(x))
    except Exception:
        return np.nan, int(len(x))


def paired_wilcoxon(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 3 or np.allclose(x - y, 0):
        return np.nan, int(len(x))
    try:
        p = wilcoxon(x, y, alternative="two-sided", method="auto").pvalue
        return float(p), int(len(x))
    except Exception:
        return np.nan, int(len(x))


def bh_adjust_by_family(df: pd.DataFrame, p_col: str, family_cols: List[str], out_col="p_fdr"):
    df = df.copy()
    df[out_col] = np.nan
    if df.empty:
        return df
    for _, sub in df.groupby(family_cols, dropna=False):
        valid = sub[p_col].notna()
        if valid.any():
            adj = multipletests(sub.loc[valid, p_col].to_numpy(float), method="fdr_bh")[1]
            df.loc[sub.index[valid], out_col] = adj
    return df


def aggregate_window_metrics(window_metric_path: str, out_dir: str):
    df = pd.read_csv(window_metric_path)
    if df.empty:
        raise RuntimeError("No window-level metric records.")
    seizure_keys = ["patient", "seizure", "band", "stage", "lap", "rg_step", "null_scheme", "metric"]
    seizure_df = (
        df.groupby(seizure_keys, as_index=False)
        .agg(
            observed=("observed", "mean"),
            null_mean=("null_mean", "mean"),
            n_windows=("window_idx", "nunique"),
            window_delta=("delta", "mean"),
            delta_for_inference=("delta_for_inference", "mean"),
        )
    )
    seizure_df["delta"] = seizure_df.observed - seizure_df.null_mean
    seizure_df.to_csv(os.path.join(out_dir, "seizure_level_metrics.csv"), index=False)
    patient_keys = ["patient", "band", "stage", "lap", "rg_step", "null_scheme", "metric"]
    patient_df = (
        seizure_df.groupby(patient_keys, as_index=False)
        .agg(
            observed=("observed", "mean"),
            null_mean=("null_mean", "mean"),
            n_seizures=("seizure", "nunique"),
            n_windows=("n_windows", "sum"),
            delta_for_inference=("delta_for_inference", "mean"),
        )
    )
    patient_df["delta"] = patient_df.observed - patient_df.null_mean
    patient_df.to_csv(os.path.join(out_dir, "patient_level_metrics.csv"), index=False)
    enrichment_rows = []
    group_cols = ["band", "stage", "lap", "rg_step", "null_scheme", "metric"]
    for key, sub in patient_df.groupby(group_cols):
        band, stage, lap, step, scheme, metric = key
        x = sub.delta_for_inference.to_numpy(float)
        x = x[np.isfinite(x)]
        p, n = one_sample_wilcoxon_zero(x)
        ci_low, ci_high = bootstrap_median_ci(x, seed=BASE_SEED + int(step) + int(lap))
        enrichment_rows.append({
            "band": band, "stage": stage, "lap": lap, "rg_step": int(step),
            "null_scheme": scheme, "metric": metric,
            "analysis_family": "coassignment" if metric in PAIR_METRICS else "zone_structure",
            "n_patients": n,
            "median_observed": float(np.median(sub.observed.dropna())) if sub.observed.notna().any() else np.nan,
            "median_null_mean": float(np.median(sub.null_mean.dropna())) if sub.null_mean.notna().any() else np.nan,
            "median_delta": float(np.median(x)) if len(x) else np.nan,
            "q25_delta": float(np.quantile(x, 0.25)) if len(x) else np.nan,
            "q75_delta": float(np.quantile(x, 0.75)) if len(x) else np.nan,
            "median_delta_ci_low": ci_low, "median_delta_ci_high": ci_high,
            "n_positive_delta": int(np.sum(x > 0)), "p": p,
        })
    enrichment_df = pd.DataFrame(enrichment_rows)
    enrichment_df = bh_adjust_by_family(enrichment_df, "p", ["null_scheme", "analysis_family"], "p_fdr")
    enrichment_df.to_csv(os.path.join(out_dir, "patient_enrichment_stats.csv"), index=False)
    contrast_rows = []
    stage_pairs = [("Pre", "Ictal"), ("Ictal", "Post"), ("Pre", "Post")]
    contrast_group = ["band", "lap", "rg_step", "null_scheme", "metric"]
    for key, sub in patient_df.groupby(contrast_group):
        band, lap, step, scheme, metric = key
        pivot = sub.pivot(index="patient", columns="stage", values="delta_for_inference")
        for s1, s2 in stage_pairs:
            if s1 not in pivot.columns or s2 not in pivot.columns:
                continue
            p, n = paired_wilcoxon(pivot[s1].to_numpy(float), pivot[s2].to_numpy(float))
            d = pivot[s2] - pivot[s1]
            d = d[np.isfinite(d)]
            contrast_rows.append({
                "band": band, "lap": lap, "rg_step": int(step),
                "null_scheme": scheme, "metric": metric,
                "analysis_family": "coassignment" if metric in PAIR_METRICS else "zone_structure",
                "comparison": f"{s1}_vs_{s2}", "n_patients": n,
                "median_delta_change": float(np.median(d)) if len(d) else np.nan,
                "p": p,
            })
    contrasts = pd.DataFrame(contrast_rows)
    contrasts = bh_adjust_by_family(contrasts, "p", ["null_scheme", "analysis_family"], "p_fdr")
    contrasts.to_csv(os.path.join(out_dir, "patient_stage_contrasts.csv"), index=False)
    return seizure_df, patient_df, enrichment_df, contrasts


def aggregate_first_mixing(contact_file: str, out_dir: str):
    if not os.path.exists(contact_file) or os.path.getsize(contact_file) == 0:
        return None, None
    contact = pd.read_csv(contact_file)
    if contact.empty:
        return None, None
    window_keys = ["patient", "seizure", "band", "stage", "window_idx", "lap", "Zone"]
    rows = []
    for key, sub in contact.groupby(window_keys):
        patient, seizure, band, stage, window_idx, lap, zone = key
        last_level = int(sub["last_observed_rg_level"].max())
        first = sub["first_mixed_rg_level"].to_numpy(float)
        row = {
            "patient": int(patient), "seizure": int(seizure),
            "band": band, "stage": stage, "window_idx": int(window_idx),
            "lap": str(lap).zfill(2), "Zone": zone,
            "n_contacts": int(len(sub)), "last_observed_rg_level": last_level,
            "fraction_never_mixed_by_last_level": float(np.mean(sub["not_mixed_by_last_level"].astype(bool))),
            "median_first_mixed_level_observed": float(np.nanmedian(first)) if np.isfinite(first).any() else np.nan,
        }
        for level in [1, 2, 3]:
            if level <= last_level:
                mixed = np.isfinite(first) & (first <= level)
                row[f"fraction_mixed_by_level_{level}"] = float(np.mean(mixed))
                row[f"fraction_unmixed_at_level_{level}"] = float(np.mean(~mixed))
            else:
                row[f"fraction_mixed_by_level_{level}"] = np.nan
                row[f"fraction_unmixed_at_level_{level}"] = np.nan
        rows.append(row)
    window_df = pd.DataFrame(rows)
    window_df.to_csv(os.path.join(out_dir, "first_mixing_window_summary.csv"), index=False)
    seizure_keys = ["patient", "seizure", "band", "stage", "lap", "Zone"]
    seizure_agg = {
        "fraction_never_mixed_by_last_level": ("fraction_never_mixed_by_last_level", "mean"),
        "n_windows": ("window_idx", "nunique"),
    }
    for level in [1, 2, 3]:
        seizure_agg[f"fraction_mixed_by_level_{level}"] = (f"fraction_mixed_by_level_{level}", "mean")
        seizure_agg[f"fraction_unmixed_at_level_{level}"] = (f"fraction_unmixed_at_level_{level}", "mean")
        seizure_agg[f"n_windows_level_{level}"] = (f"fraction_unmixed_at_level_{level}", "count")
    seizure_df = window_df.groupby(seizure_keys, as_index=False).agg(**seizure_agg)
    seizure_df.to_csv(os.path.join(out_dir, "first_mixing_seizure_summary.csv"), index=False)
    patient_keys = ["patient", "band", "stage", "lap", "Zone"]
    patient_agg = {
        "fraction_never_mixed_by_last_level": ("fraction_never_mixed_by_last_level", "mean"),
        "n_seizures": ("seizure", "nunique"),
        "n_windows": ("n_windows", "sum"),
    }
    for level in [1, 2, 3]:
        patient_agg[f"fraction_mixed_by_level_{level}"] = (f"fraction_mixed_by_level_{level}", "mean")
        patient_agg[f"fraction_unmixed_at_level_{level}"] = (f"fraction_unmixed_at_level_{level}", "mean")
        patient_agg[f"n_windows_level_{level}"] = (f"n_windows_level_{level}", "sum")
    patient_df = seizure_df.groupby(patient_keys, as_index=False).agg(**patient_agg)
    patient_df.to_csv(os.path.join(out_dir, "first_mixing_patient_summary.csv"), index=False)
    contrast_rows = []
    for key, sub in patient_df.groupby(["band", "stage", "lap"]):
        band, stage, lap = key
        for level in [1, 2, 3]:
            metric = f"fraction_unmixed_at_level_{level}"
            pivot = sub.pivot(index="patient", columns="Zone", values=metric)
            for z1, z2 in [("EZ", "PZ"), ("EZ", "NIZ"), ("PZ", "NIZ")]:
                if z1 not in pivot.columns or z2 not in pivot.columns:
                    continue
                p, n = paired_wilcoxon(pivot[z1].to_numpy(float), pivot[z2].to_numpy(float))
                d = (pivot[z1] - pivot[z2]).dropna()
                contrast_rows.append({
                    "band": band, "stage": stage, "lap": str(lap).zfill(2),
                    "rg_level": level, "metric": metric,
                    "comparison": f"{z1}_vs_{z2}", "n_patients": n,
                    "median_difference": float(np.median(d)) if len(d) else np.nan,
                    "p": p,
                })
    contrast = pd.DataFrame(contrast_rows)
    if not contrast.empty:
        contrast = bh_adjust_by_family(contrast, "p", ["band", "stage", "lap"], "p_fdr")
    contrast.to_csv(os.path.join(out_dir, "first_mixing_zone_contrasts.csv"), index=False)
    return patient_df, contrast


META_FIELDS = [
    "patient", "seizure", "band", "stage", "window_idx", "t_rel_pre",
    "fs", "n_channels", "n0_original", "n1_original", "n2_original",
]
METRIC_FIELDS = META_FIELDS + [
    "lap", "rg_step", "null_scheme", "permutation_seed", "n_permutations", "metric",
    "observed", "null_mean", "null_sd", "null_q025", "null_q975",
    "p_upper", "p_lower", "p_two_sided", "n_null_metric_unique",
    "n_unique_label_permutations", "null_degenerate", "null_test_usable",
    "delta", "delta_for_inference",
]
LEVEL_FIELDS = META_FIELDS + [
    "lap", "rg_step", "n0", "n1", "n2", "tau_star_to_next", "n0_next",
    "n0_ratio_to_next", "valid_tau_fraction", "n_valid_tau", "tau_boundary",
    "min_dN_dlog10tau", "termination_reason",
]
LINEAGE_FIELDS = META_FIELDS + [
    "lap", "rg_step", "Channel", "Original_Channel", "Electrode", "Contact", "ROI", "Zone",
    "supernode_id", "supernode_size", "supernode_dominant_zone", "supernode_zone_purity",
    "supernode_zone_composition_entropy", "supernode_roi_composition_entropy",
    "supernode_zone_category", "is_zone_pure_supernode",
]
COMPOSITION_FIELDS = META_FIELDS + [
    "lap", "rg_step", "supernode_id", "n_members", "n_EZ", "n_PZ", "n_NIZ",
    "n_ROI", "dominant_zone", "zone_purity", "zone_composition_entropy",
    "roi_composition_entropy", "zone_category", "zone_counts", "roi_counts",
]
TAU_FIELDS = META_FIELDS + ["lap", "rg_level", "tau", "N_after", "dN_dlog10tau", "tau_star"]
FIRST_MIX_FIELDS = META_FIELDS + [
    "lap", "Channel", "Original_Channel", "Electrode", "Contact", "ROI", "Zone",
    "first_mixed_rg_level", "not_mixed_by_last_level", "last_observed_rg_level",
]
FAILURE_FIELDS = ["patient", "seizure", "band", "stage", "window_idx", "lap", "error", "traceback"]


def process_event_band(task: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    out = {k: [] for k in ["metrics", "levels", "lineage", "composition", "tau", "first_mix", "failures", "window_manifest"]}
    pid = int(task["pid"])
    sz = int(task["sz"])
    band = task["band"]
    band_idx = int(task["band_idx"])
    pch = task["pch"]
    event = SimpleNamespace(**task["event"])
    n_channels = len(pch)
    zones = pch.Zone.to_numpy()
    zone_codes = np.array([ZONE_TO_CODE[z] for z in zones], dtype=np.int8)
    electrodes = pch.Electrode.to_numpy()
    roi_values = pch.ROI.to_numpy()
    _, roi_codes = np.unique(roi_values, return_inverse=True)
    mat_file = os.path.join(DATA_DIR, f"P{pid:03d}_SZ{sz:02d}_{band}.mat")
    try:
        if not os.path.exists(mat_file):
            raise FileNotFoundError(mat_file)
        data = load_data_mat(mat_file)
        data = ensure_channel_first(data, n_channels)
        phase_data = extract_phase_full_recording(data)
        windows = get_windows(phase_data, event, band)
        print(f"P{pid:03d} SZ{sz:02d} {band}: channels={n_channels}, windows={len(windows)}")
        for win in windows:
            stage = win["stage"]
            widx = int(win["window_idx"])
            meta = {
                "patient": pid, "seizure": sz, "band": band, "stage": stage,
                "window_idx": widx, "t_rel_pre": float(win["t_rel_pre"]),
                "fs": int(event.fs), "n_channels": n_channels,
            }
            try:
                sc = construct_complex(win["X"], n_channels)
                meta.update({
                    "n0_original": int(sc["n0"]),
                    "n1_original": int(sc["n1"]),
                    "n2_original": int(sc["n2"]),
                })
                out["window_manifest"].append({**meta, "status": "ok"})
            except Exception as exc:
                out["window_manifest"].append({**meta, "status": "complex_failure"})
                out["failures"].append({
                    "patient": pid, "seizure": sz, "band": band,
                    "stage": stage, "window_idx": widx, "lap": "",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                })
                continue
            seed = (
                BASE_SEED + pid * 10000000 + sz * 100000
                + band_idx * 10000
                + {"Pre": 1000, "Ictal": 2000, "Post": 3000}[stage]
                + widx
            )
            permutation_bank = {}
            permutation_counts = {}
            for null_idx, scheme in enumerate(NULL_SCHEMES):
                rng = np.random.default_rng(seed + (null_idx + 1) * 100000000)
                perms, n_unique = generate_label_permutations(zone_codes, electrodes, N_SURROGATE, rng, scheme)
                permutation_bank[scheme] = perms
                permutation_counts[scheme] = n_unique
                if SAVE_NULL_DRAWS_FOR_PILOT and (pid, sz) in NULL_DRAW_CASES:
                    null_draw_dir = os.path.join(OUT_DIR, "null_draws")
                    Path(null_draw_dir).mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(
                        os.path.join(null_draw_dir, f"P{pid:03d}_SZ{sz:02d}_{band}_{stage}_w{widx:02d}_{scheme}.npz"),
                        zone_permutations=perms,
                    )
            for lap in LAPS:
                try:
                    rg = run_rg_lineage(sc, lap)
                    levels = rg["levels"]
                    transitions = rg["transitions"]
                    assignment_by_level = {int(x["rg_step"]): np.asarray(x["assignment"], dtype=int) for x in levels}
                    for level_info in levels:
                        s = int(level_info["rg_step"])
                        sc_s = level_info["sc"]
                        assignment = level_info["assignment"]
                        outgoing = next((x for x in transitions if int(x["rg_level"]) == s), None)
                        out["levels"].append({
                            **meta, "lap": lap, "rg_step": s,
                            "n0": int(sc_s["n0"]), "n1": int(sc_s["n1"]), "n2": int(sc_s["n2"]),
                            "tau_star_to_next": outgoing["tau_star"] if outgoing else np.nan,
                            "n0_next": outgoing["n0_after"] if outgoing else np.nan,
                            "n0_ratio_to_next": outgoing["n0_ratio"] if outgoing else np.nan,
                            "valid_tau_fraction": outgoing["valid_tau_fraction"] if outgoing else np.nan,
                            "n_valid_tau": outgoing["n_valid_tau"] if outgoing else np.nan,
                            "tau_boundary": outgoing["tau_boundary"] if outgoing else np.nan,
                            "min_dN_dlog10tau": outgoing["min_dN_dlog10tau"] if outgoing else np.nan,
                            "termination_reason": rg["termination"],
                        })
                        if SAVE_LINEAGE or SAVE_SUPERNODE_COMPOSITION:
                            comp_rows, lineage_rows = composition_rows(meta, lap, s, assignment, pch)
                            if SAVE_LINEAGE:
                                out["lineage"].extend(lineage_rows)
                            if SAVE_SUPERNODE_COMPOSITION:
                                out["composition"].extend(comp_rows)
                        observed_all = calculate_label_metrics(assignment, zone_codes[None, :], roi_codes)
                        for scheme in NULL_SCHEMES:
                            null_all = calculate_label_metrics(assignment, permutation_bank[scheme], roi_codes)
                            for metric in ALL_METRICS:
                                obs = float(observed_all[metric][0])
                                summary = summarize_null(obs, null_all[metric], permutation_counts[scheme])
                                mu = summary["null_mean"]
                                out["metrics"].append({
                                    **meta, "lap": lap, "rg_step": s,
                                    "null_scheme": scheme,
                                    "permutation_seed": int(seed + (NULL_SCHEMES.index(scheme) + 1) * 100000000),
                                    "n_permutations": int(N_SURROGATE),
                                    "metric": metric, "observed": obs,
                                    **summary,
                                    "delta": obs - mu if np.isfinite(obs) and np.isfinite(mu) else np.nan,
                                    "null_test_usable": bool(permutation_counts[scheme] >= MIN_UNIQUE_PERMUTATIONS_FOR_P),
                                    "delta_for_inference": (
                                        obs - mu
                                        if np.isfinite(obs) and np.isfinite(mu)
                                        and permutation_counts[scheme] >= MIN_UNIQUE_PERMUTATIONS_FOR_P
                                        else np.nan
                                    ),
                                })
                        if SAVE_ALL_TAU_CURVES:
                            for scan in rg["tau_scans"]:
                                if int(scan["rg_level"]) != s:
                                    continue
                                for tau, n_after, deriv in zip(TAU_GRID, scan["N_tau"], scan["dN"]):
                                    out["tau"].append({
                                        **meta, "lap": lap, "rg_level": int(scan["rg_level"]),
                                        "tau": float(tau),
                                        "N_after": float(n_after) if np.isfinite(n_after) else np.nan,
                                        "dN_dlog10tau": float(deriv) if np.isfinite(deriv) else np.nan,
                                        "tau_star": float(scan["tau_star"]),
                                    })
                    first, censored, last_level = contact_first_mixing(assignment_by_level, zone_codes)
                    for i, ch in pch.iterrows():
                        out["first_mix"].append({
                            **meta, "lap": lap,
                            "Channel": int(ch.Channel), "Original_Channel": int(ch.Original_Channel),
                            "Electrode": str(ch.Electrode), "Contact": int(ch.Contact),
                            "ROI": str(ch.ROI), "Zone": str(ch.Zone),
                            "first_mixed_rg_level": float(first[i]) if np.isfinite(first[i]) else np.nan,
                            "not_mixed_by_last_level": bool(censored[i]),
                            "last_observed_rg_level": int(last_level),
                        })
                    print(
                        f"  {stage} w{widx:02d} L{lap}: "
                        + " -> ".join(str(x["sc"]["n0"]) for x in levels)
                        + f" ({rg['termination']})"
                    )
                except Exception as exc:
                    print(f"  [RG ERROR] L{lap}: {exc}")
                    out["failures"].append({
                        "patient": pid, "seizure": sz, "band": band,
                        "stage": stage, "window_idx": widx, "lap": lap,
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                    })
    except Exception as exc:
        print(f"  [TASK ERROR] P{pid:03d} SZ{sz:02d} {band}: {exc}")
        out["failures"].append({
            "patient": pid, "seizure": sz, "band": band,
            "stage": "", "window_idx": "", "lap": "",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        })
    return out

def main():
    t0 = time.time()
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    channel_df = load_channel_table()
    event_df = load_event_table()
    coverage_df = validate_tables(channel_df, event_df)
    coverage_df.to_csv(os.path.join(OUT_DIR, "patient_channel_coverage.csv"), index=False)
    events = select_events(event_df)
    n_events = int(events[["patient", "seizure"]].drop_duplicates().shape[0])
    print(f"Selected {n_events} seizures from {events.patient.nunique()} patients.")
    if RUN_MODE == "all" and EXPECTED_N_SEIZURES is not None and n_events != EXPECTED_N_SEIZURES:
        print(f"[WARNING] Expected {EXPECTED_N_SEIZURES} seizures, event table contains {n_events}.")
    print(events.groupby("patient").seizure.nunique().to_string())
    config = {
        "DATA_DIR": DATA_DIR, "CHANNEL_XLS": CHANNEL_XLS, "INFO_XLS": INFO_XLS,
        "RUN_MODE": RUN_MODE, "selected_seizures": n_events,
        "selected_patients": int(events.patient.nunique()),
        "BANDS": BANDS, "BAND_CONFIG": BAND_CONFIG,
        "SPARSITY": SPARSITY, "I_SPDPE": I_SPDPE,
        "N_WINDOWS_PER_STAGE": N_WINDOWS_PER_STAGE, "POST_LEN": POST_LEN,
        "DATA_TIME_ORIGIN": DATA_TIME_ORIGIN, "INPUT_IS_PHASE": INPUT_IS_PHASE,
        "LAPS": LAPS, "N_RG_STEPS": N_RG_STEPS,
        "TAU_GRID": [float(TAU_GRID[0]), float(TAU_GRID[-1]), int(len(TAU_GRID))],
        "N_SURROGATE": N_SURROGATE, "NULL_SCHEMES": NULL_SCHEMES,
        "MIN_UNIQUE_PERMUTATIONS_FOR_P": MIN_UNIQUE_PERMUTATIONS_FOR_P,
        "N_JOBS": N_JOBS,
        "permutation_policy": "One set of label permutations per window reused across both Laplacians and every RG level; global and within-electrode shuffling.",
        "aggregation_policy": "Windows averaged within seizure; seizure means averaged within patient; inference uses patient as unit.",
    }
    write_json(os.path.join(OUT_DIR, "analysis_config.json"), config)
    tasks = []
    for event in events.itertuples(index=False):
        pid = int(event.patient)
        sz = int(event.seizure)
        pch = patient_channel_table(channel_df, pid)
        for band_idx, band in enumerate(BANDS):
            tasks.append({
                "pid": pid, "sz": sz, "band": band, "band_idx": band_idx,
                "event": {
                    "patient": pid, "seizure": sz,
                    "Pre": int(event.Pre), "Episode": int(event.Episode),
                    "End": int(event.End), "fs": int(event.fs),
                },
                "pch": pch,
            })
    results = Parallel(n_jobs=N_JOBS, backend="loky", verbose=5)(
        delayed(process_event_band)(task) for task in tasks
    )
    writers = {
        "metrics": GzipCSVWriter(os.path.join(OUT_DIR, "window_metrics.csv.gz"), METRIC_FIELDS),
        "levels": GzipCSVWriter(os.path.join(OUT_DIR, "rg_level_summary.csv.gz"), LEVEL_FIELDS),
        "lineage": GzipCSVWriter(os.path.join(OUT_DIR, "lineage_membership.csv.gz"), LINEAGE_FIELDS),
        "composition": GzipCSVWriter(os.path.join(OUT_DIR, "supernode_composition.csv.gz"), COMPOSITION_FIELDS),
        "tau": GzipCSVWriter(os.path.join(OUT_DIR, "tau_scan_curves.csv.gz"), TAU_FIELDS),
        "first_mix": GzipCSVWriter(os.path.join(OUT_DIR, "contact_first_mixing.csv.gz"), FIRST_MIX_FIELDS),
        "failures": GzipCSVWriter(os.path.join(OUT_DIR, "failures.csv.gz"), FAILURE_FIELDS),
    }
    window_manifest = []
    try:
        for res in results:
            for key, writer in writers.items():
                writer.writerows(res[key])
            window_manifest.extend(res["window_manifest"])
    finally:
        for w in writers.values():
            w.close()
    pd.DataFrame(window_manifest).to_csv(os.path.join(OUT_DIR, "window_manifest.csv"), index=False)
    metric_path = os.path.join(OUT_DIR, "window_metrics.csv.gz")
    if not os.path.exists(metric_path) or os.path.getsize(metric_path) == 0:
        raise RuntimeError("No window metrics were written; inspect failures.csv.gz.")
    seizure_df, patient_df, enrichment_df, contrast_df = aggregate_window_metrics(metric_path, OUT_DIR)
    first_mix_patient, first_mix_contrasts = aggregate_first_mixing(
        os.path.join(OUT_DIR, "contact_first_mixing.csv.gz"), OUT_DIR
    )
    run_summary = {
        "selected_seizures": n_events,
        "selected_patients": int(events.patient.nunique()),
        "successful_windows": int((pd.DataFrame(window_manifest).status == "ok").sum()) if window_manifest else 0,
        "metric_rows": int(sum(1 for _ in gzip.open(metric_path, "rt", encoding="utf-8")) - 1),
        "seizure_level_metric_rows": int(len(seizure_df)),
        "patient_level_metric_rows": int(len(patient_df)),
        "patient_enrichment_tests": int(len(enrichment_df)),
        "patient_stage_contrasts": int(len(contrast_df)),
        "first_mixing_patient_rows": int(len(first_mix_patient)) if first_mix_patient is not None else 0,
        "first_mixing_zone_contrasts": int(len(first_mix_contrasts)) if first_mix_contrasts is not None else 0,
        "elapsed_minutes": (time.time() - t0) / 60.0,
        "output_dir": str(Path(OUT_DIR).resolve()),
    }
    write_json(os.path.join(OUT_DIR, "run_summary.json"), run_summary)
    print("\nExperiment completed.")
    print(json.dumps(run_summary, indent=2))

if __name__ == "__main__":
    main()