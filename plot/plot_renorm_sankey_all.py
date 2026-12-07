import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch, Rectangle, Patch
from collections import Counter
from core.construct_simplicial_complexes import simplicial_complex_mvts, convert_to_scomplex_format
from core.renormalize import renormalize_single_step
from core import scomplex
from core.utils import load_data_mat, sliding_windows

# 1. Configuration
plt.rcParams["font.family"] = "Arial"
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False

DATA_DIR = "../data/SEEG/processed_data/ictal_multichannel"
CHANNEL_FILE = "../data/SEEG/Patient_Channel_Information.xlsx"
EVENT_FILE = "../data/SEEG/Patient_Information_Table.xlsx"
EVENT_SHEET = "ictal"

BAND = "Gamma"
STAGES = ["Pre", "Ictal", "Post"]

N_STEPS = 3
I = 20
SPARSITY = 0.6
TAU_GRID = np.logspace(-3, 3, 100)

# High-saturation ROI colors
ROI_COLORS = {
    'HIP': '#1f77b4', 'MTG': '#ff7f0e', 'ITG': '#2ca02c',
    'STG': '#d62728', 'PTG': '#9467bd', 'INS': '#8c564b',
    'ACC': '#e377c2', 'PAR': '#7f7f7f', 'AMYG': '#bcbd22',
    'IFG': '#17becf', 'FP': '#9edae5', 'OFC': '#f7b6d2',
    'CEN': '#c5b0d5', 'MCC': '#c49c94', 'PCC': '#dbdb8d',
    'SMAL': '#98df8a', 'TPO': '#ff9896', 'CIS': '#c5b0d5',
    'CGS': '#ffbb78', 'default': '#7f7f7f'
}

# 2. Data preparation
def load_event_table():
    """Load the seizure event table with Pre, Episode, End, and sampling rate."""
    df = pd.read_excel(EVENT_FILE, sheet_name=EVENT_SHEET)
    df["Pxxx"] = df["Pxxx"].ffill()
    df["fs"] = df["fs"].ffill()
    df["patient"] = df["Pxxx"].astype(str).str.extract(r"P?(\d+)", expand=False)
    df["seizure"] = df["SZxx"].astype(str).str.extract(r"SZ?(\d+)", expand=False)
    df = df.dropna(subset=["patient", "seizure", "Pre", "Episode", "End", "fs"]).copy()
    for c in ["patient", "seizure", "Pre", "Episode", "End", "fs"]:
        df[c] = pd.to_numeric(df[c], errors="raise").astype(int)
    return df.drop_duplicates(subset=["patient", "seizure"]).reset_index(drop=True)

def load_window(patient_id, seizure_id, band, stage, pre, episode, end, fs):
    """Extract a representative sliding window for a given patient, seizure, and stage."""
    fpath = os.path.join(DATA_DIR, f"{patient_id}_{seizure_id}_{band}.mat")
    if not os.path.exists(fpath):
        return None, None

    data = load_data_mat(fpath)

    if stage == "Pre":
        t1, t2 = 0, episode - pre
    elif stage == "Ictal":
        t1, t2 = episode - pre, end - pre
    else:
        t1, t2 = end - pre, data.shape[1] / fs

    idx1, idx2 = int(t1 * fs), int(t2 * fs)
    if idx1 >= idx2 or idx1 >= data.shape[1]:
        return None, None

    data_stage = data[:, idx1:idx2]
    windows = sliding_windows(data_stage, fs, 1.0, 0.5)
    if len(windows) == 0:
        return None, None

    # Use the middle window for representation
    return windows[len(windows) // 2], t1

def load_channel_info(patient_id):
    """Load and map anatomical ROI information for the given patient."""
    df = pd.read_excel(CHANNEL_FILE)
    pat_num = int(patient_id.replace("P", ""))
    df = df[df['Patient'] == pat_num].reset_index(drop=True)

    node_names, node_colors, node_rois = [], [], []
    for _, row in df.iterrows():
        roi_clean = str(row['ROI']).split('.')[0]
        node_names.append(f"{row['Electrode']}{row['Contact']}")
        node_colors.append(ROI_COLORS.get(roi_clean, ROI_COLORS['default']))
        node_rois.append(roi_clean)
    return node_names, node_colors, node_rois

# 3. Core computation
def compute_renorm_history(sc, lap="01", n_steps=3):
    """Compute renormalization lineage across n_steps."""
    k, l = int(lap[0]), int(lap[1])
    history = [{"n0": sc["n0"], "mapnodes": np.arange(sc["n0"]), "tau_star": np.nan}]
    sc_cur = sc

    for step in range(1, n_steps + 1):
        if sc_cur["n0"] <= 1:
            for extra in range(step, n_steps + 1):
                history.append({"n0": 1, "mapnodes": np.zeros(1, dtype=int), "tau_star": np.nan})
            break

        L = scomplex.XO_laplacian(sc_cur, k=k, l=l)
        D, U = np.linalg.eigh(L)
        Ns = np.full(len(TAU_GRID), np.nan, dtype=float)

        for it, tau in enumerate(TAU_GRID):
            try:
                new_sc = renormalize_single_step(sc_cur, tau, k, l, D=D, U=U, VERBOSE=False)[0]
                Ns[it] = new_sc["n0"]
            except Exception:
                Ns[it] = np.nan

        log_tau = np.log10(TAU_GRID)
        dN = np.gradient(Ns, log_tau)
        i_min = int(np.nanargmin(dN)) if not np.all(np.isnan(dN)) else len(TAU_GRID) // 2
        tau_star = float(TAU_GRID[i_min])

        try:
            sc_next, mapnodes, _ = renormalize_single_step(sc_cur, tau_star, k, l, D=D, U=U, VERBOSE=False)
        except Exception:
            sc_next = sc_cur
            mapnodes = np.arange(sc_cur["n0"])

        history.append({"n0": sc_next["n0"], "mapnodes": mapnodes, "tau_star": tau_star})
        sc_cur = sc_next

    return history

# 4. Sankey diagram plotting
def draw_sankey_optimized(history, node_names, node_colors, node_rois, out_path):
    n_layers = len(history)
    base_height = 3.0
    gap = 0.8

    layer_info = []

    # Layer 0
    n0 = len(node_names)
    roi_rank = {}
    for r in node_rois:
        if r not in roi_rank:
            roi_rank[r] = len(roi_rank)
    initial_order = np.argsort([roi_rank[r] * 10000 + i for i, r in enumerate(node_rois)])

    y0 = np.zeros(n0)
    y0[initial_order] = np.arange(n0) * (base_height + gap)

    labels0 = [""] * n0
    k = 0
    while k < n0:
        roi = node_rois[initial_order[k]]
        j = k
        while j < n0 and node_rois[initial_order[j]] == roi:
            j += 1
        mid = (k + j - 1) // 2
        labels0[initial_order[mid]] = roi
        k = j

    layer_info.append({
        'y_centers': y0,
        'heights': [base_height] * n0,
        'colors': {i: node_colors[i] for i in range(n0)},
        'labels': labels0,
        'sns': list(range(n0)),
        'nodes_count': [1] * n0,
    })

    # Layers 1..N
    for step in range(1, n_layers):
        mapnodes = history[step]["mapnodes"]
        unique_sns = np.unique(mapnodes)

        sn_data = {}
        for sn in unique_sns:
            members = np.where(mapnodes == sn)[0]
            member_rois = [node_rois[m] for m in members]
            roi_counts = Counter(member_rois)
            majority_roi = roi_counts.most_common(1)[0][0]
            color = ROI_COLORS.get(majority_roi, ROI_COLORS['default'])
            height = len(members) * base_height

            prev_y = layer_info[-1]['y_centers']
            mean_y = np.mean([prev_y[m] for m in members])

            sn_data[sn] = {
                'members': members, 'height': height, 'color': color,
                'mean_y': mean_y, 'n_nodes': len(members), 'roi_str': majority_roi,
            }

        sorted_sns = sorted(unique_sns, key=lambda x: sn_data[x]['mean_y'])
        current_y = 0.0
        new_y_centers, new_heights = {}, {}
        new_colors_dict = {}
        new_n_nodes = []

        for sn in sorted_sns:
            h = sn_data[sn]['height']
            new_y_centers[sn] = current_y + h / 2
            new_heights[sn] = h
            new_colors_dict[sn] = sn_data[sn]['color']
            new_n_nodes.append(sn_data[sn]['n_nodes'])
            current_y += h + gap

        if current_y > 0:
            shift = (n0 * (base_height + gap) - current_y) / 2
            for sn in new_y_centers:
                new_y_centers[sn] += shift

        rois_seq = [sn_data[sn]['roi_str'] for sn in sorted_sns]
        new_labels = [""] * len(rois_seq)
        k = 0
        while k < len(rois_seq):
            roi = rois_seq[k]
            j = k
            while j < len(rois_seq) and rois_seq[j] == roi:
                j += 1
            mid = (k + j - 1) // 2
            new_labels[mid] = roi
            k = j

        layer_info.append({
            'y_centers': new_y_centers,
            'heights': new_heights,
            'colors': new_colors_dict,
            'labels': new_labels,
            'sns': sorted_sns,
            'nodes_count': new_n_nodes,
        })

    # Drawing
    fig, ax = plt.subplots(figsize=(30, 20))
    ax.axis('off')
    X_POSITIONS = np.arange(n_layers) * 6.5

    # Draw links
    for step in range(n_layers - 1):
        mapnodes = history[step + 1]["mapnodes"]
        prev_layer, curr_layer = layer_info[step], layer_info[step + 1]

        target_offsets = {sn: 0.0 for sn in curr_layer['sns']}

        for i, sn in enumerate(mapnodes):
            h = prev_layer['heights'][i]
            src_y_bottom = prev_layer['y_centers'][i] - h / 2
            src_y_top = src_y_bottom + h

            tgt_h = curr_layer['heights'][sn]
            n_sources = np.sum(mapnodes == sn)
            tgt_h_segment = tgt_h / n_sources
            tgt_y_bottom = curr_layer['y_centers'][sn] - tgt_h / 2 + target_offsets[sn]
            tgt_y_top = tgt_y_bottom + tgt_h_segment
            target_offsets[sn] += tgt_h_segment

            color = prev_layer['colors'][i]

            x_start = X_POSITIONS[step] + 0.15
            x_end = X_POSITIONS[step + 1] - 0.15
            cx1 = x_start + 0.6 * (x_end - x_start)
            cx2 = x_start + 0.4 * (x_end - x_start)

            verts_top = [(x_start, src_y_top), (cx1, src_y_top), (cx2, tgt_y_top), (x_end, tgt_y_top)]
            verts_bottom = [(x_start, src_y_bottom), (cx1, src_y_bottom), (cx2, tgt_y_bottom), (x_end, tgt_y_bottom)]
            verts = verts_top + verts_bottom[::-1] + [(x_start, src_y_top)]

            codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4,
                     Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY]

            path = Path(verts, codes)
            patch = PathPatch(path, facecolor=color, edgecolor='none', alpha=0.35, zorder=2)
            ax.add_patch(patch)

    # Draw node rectangles and labels
    for step in range(n_layers):
        X = X_POSITIONS[step]
        layer = layer_info[step]

        if step == 0:
            for i in range(n0):
                y_bot = layer['y_centers'][i] - layer['heights'][i] / 2
                rect = Rectangle((X - 0.2, y_bot), 0.4, layer['heights'][i],
                                 facecolor=layer['colors'][i], edgecolor='black',
                                 linewidth=1.2, zorder=4)
                ax.add_patch(rect)

                if layer['labels'][i]:
                    ax.text(X - 0.4, layer['y_centers'][i], layer['labels'][i],
                            ha='right', va='center', fontsize=24, zorder=6)
        else:
            last_y = -999.0
            for idx, sn in enumerate(layer['sns']):
                y_bot = layer['y_centers'][sn] - layer['heights'][sn] / 2
                rect = Rectangle((X - 0.2, y_bot), 0.4, layer['heights'][sn],
                                 facecolor=layer['colors'][sn], edgecolor='black',
                                 linewidth=1.2, zorder=4)
                ax.add_patch(rect)

                if layer['labels'][idx]:
                    current_y = layer['y_centers'][sn]
                    if abs(current_y - last_y) > 4.0:
                        ax.text(X + 0.4, current_y, layer['labels'][idx],
                                ha='left', va='center', fontsize=24, zorder=6)
                        last_y = current_y

    # Align titles horizontally using the global max y
    max_y_global = max(
        max(l['y_centers'].values()) if isinstance(l['y_centers'], dict) else max(l['y_centers'])
        for l in layer_info
    )

    for step in range(n_layers):
        title = "Original Channels"
        if step > 0:
            tau_val = history[step]['tau_star']
            tau_str = f"(τ* = {tau_val:.2f})" if not np.isnan(tau_val) else ""
            title = f"Renorm Step {step} {tau_str}"

        ax.text(X_POSITIONS[step], max_y_global + 10, title,
                ha='center', va='bottom', fontsize=28, fontweight='bold')

    # Legend
    used_rois = []
    for r in node_rois:
        if r not in used_rois:
            used_rois.append(r)

    legend_elements = [
        Patch(facecolor=ROI_COLORS.get(r, ROI_COLORS['default']), edgecolor='black', label=r)
        for r in used_rois
    ]

    fig_ = ax.legend(handles=legend_elements, loc='lower center',
                     bbox_to_anchor=(0.5, -0.04), ncol=10, frameon=False,
                     fontsize=24, title="Anatomical Regions (ROIs)",
                     title_fontsize=28)
    fig_.get_title().set_fontweight('bold')

    all_y = np.concatenate(
        [list(l['y_centers'].values()) if isinstance(l['y_centers'], dict) else l['y_centers']
         for l in layer_info])

    ax.set_ylim(min(all_y) - 10, max_y_global + 25)
    ax.set_xlim(X_POSITIONS[0] - 5.0, X_POSITIONS[-1] + 5.0)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {out_path}")

# 5. Main
def main():
    os.makedirs("../figures", exist_ok=True)
    events = load_event_table()
    print(f"Loaded {len(events)} seizure events.")

    for _, row in events.iterrows():
        pid = int(row["patient"])
        sz = int(row["seizure"])
        pre, episode, end = int(row["Pre"]), int(row["Episode"]), int(row["End"])
        fs = int(row["fs"])

        patient_id = f"P{pid:03d}"
        seizure_id = f"SZ{sz:02d}"

        # Load channel mapping for the current patient
        node_names, node_colors, node_rois = load_channel_info(patient_id)
        if not node_names:
            print(f"[skip] No channel information found for {patient_id}")
            continue

        for stage in STAGES:
            print(f"Processing {patient_id} {seizure_id} | Stage: {stage}...")
            X, _ = load_window(patient_id, seizure_id, BAND, stage, pre, episode, end, fs)

            if X is None:
                print(f"  [skip] No valid data window for {stage}")
                continue

            # Ensure enough channels are mapped
            if len(node_names) < X.shape[0]:
                node_names_pad = node_names + [f"Ch_{i}" for i in range(len(node_names), X.shape[0])]
                node_colors_pad = node_colors + ['#7f7f7f'] * (X.shape[0] - len(node_colors))
                node_rois_pad = node_rois + ['Unknown'] * (X.shape[0] - len(node_rois))
            else:
                node_names_pad, node_colors_pad, node_rois_pad = node_names, node_colors, node_rois

            try:
                simplicial = simplicial_complex_mvts(X, I, SPARSITY)
                simplices = simplicial.create_simplicial_complex()
                sc = convert_to_scomplex_format(simplices, max_dim=2)

                history = compute_renorm_history(sc, lap="01", n_steps=N_STEPS)

                out_path = f"../figures/Sankey_all/Renorm_Sankey_{patient_id}_{seizure_id}_{BAND}_{stage}.png"
                draw_sankey_optimized(history, node_names_pad, node_colors_pad, node_rois_pad, out_path)

            except Exception as exc:
                print(f"  [error] Failed to generate Sankey for {stage}: {exc}")

if __name__ == "__main__":
    main()