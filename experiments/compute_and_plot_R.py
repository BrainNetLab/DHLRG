"""
Compute the Kuramoto order parameter R(t) from saved higher-order
Kuramoto simulations, aggregate to window and realization level
"""
import os
import re
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

# 1. Configuration
DATA_DIR = "../data/synthetic_data/dataset"
OUT_DIR = "../results/order_parameter_results"

TOPOLOGIES = ["pseudofractal", "ngf_s1", "random"]
N_STATES = 5
EXPECTED_SEEDS = [0, 1, 2, 3, 4]

# Fallback coupling schedule; authoritative values are read from .npz
DEFAULT_STATE_K = [(0.2, 0.1), (0.4, 0.3), (0.7, 0.5), (1.0, 0.7), (1.4, 0.9)]

SHOW_FIGURES = False
SAVE_PDF = False  # Set to True only if PDF is explicitly required
DPI = 600

# Time-series example shown in panel b
TS_KEY = ("pseudofractal", 0)

# 2. Kuramoto order parameter
def calculate_order_parameter(theta):
    theta = np.asarray(theta, dtype=float)
    if theta.ndim != 2:
        raise ValueError("theta must have shape (N, T).")
    return np.abs(np.mean(np.exp(1j * theta), axis=0))

# 3. Analyze one simulation
def analyze_one_simulation(file_path):
    with np.load(file_path, allow_pickle=True) as data:
        theta = data["data"]
        window_centers = data["window_centers"].astype(int)
        window_labels = data["window_labels"]
        window_size = int(data["window_size"])

        N = int(data["N"]) if "N" in data else theta.shape[0]
        dt = float(data["dt"]) if "dt" in data else 0.01
        n_states_file = int(data["N_STATES"]) if "N_STATES" in data else N_STATES
        state_duration = (
            int(data["state_duration"]) if "state_duration" in data else None
        )
        state_params = (
            np.asarray(data["state_params"], dtype=float)
            if "state_params" in data else None
        )

    R_t = calculate_order_parameter(theta)
    T = theta.shape[1]

    filename = os.path.basename(file_path)
    match = re.search(
        r"kuramoto_(.+?)_N\d+_states\d+_seed(\d+)\.npz", filename
    )
    if match is None:
        raise ValueError(f"Cannot parse filename: {filename}")

    topology = match.group(1)
    seed = int(match.group(2))

    window_records = []
    for center, label in zip(window_centers, window_labels):
        if isinstance(label, bytes):
            label = label.decode("utf-8")

        state_idx = int(str(label).replace("state", ""))
        start = center - window_size // 2
        end = start + window_size

        if start < 0 or end > T:
            raise ValueError(f"Invalid window: {start}:{end}, T={T}")

        window_records.append({
            "topology": topology,
            "seed": seed,
            "N": N,
            "state": state_idx,
            "window_center": center,
            "R_window": float(np.mean(R_t[start:end])),
        })

    window_df = pd.DataFrame(window_records)
    realization_df = (
        window_df
        .groupby(["topology", "seed", "N", "state"], as_index=False)
        ["R_window"]
        .mean()
        .rename(columns={"R_window": "R_mean"})
    )

    meta = {
        "topology": topology,
        "seed": seed,
        "N": N,
        "dt": dt,
        "N_STATES": n_states_file,
        "state_duration": state_duration,
        "state_params": state_params,
    }

    return R_t, window_df, realization_df, meta

# 4. Helpers
def _get_state_params(metadata, topology):
    for seed in EXPECTED_SEEDS:
        meta = metadata.get((topology, seed))
        if meta is None or meta.get("state_params") is None:
            continue
        arr = np.asarray(meta["state_params"], dtype=float)
        if arr.ndim == 2 and arr.shape[0] >= N_STATES and arr.shape[1] >= 2:
            return arr[:N_STATES, :2]
    return np.asarray(DEFAULT_STATE_K, dtype=float)


def _save_figure(fig, basename):
    fig.savefig(os.path.join(OUT_DIR, basename + ".png"),
                dpi=DPI, bbox_inches="tight", pad_inches=0.06)
    if SAVE_PDF:
        fig.savefig(os.path.join(OUT_DIR, basename + ".pdf"),
                    bbox_inches="tight", pad_inches=0.06)


def _add_panel_letter(ax, letter, x=-0.12, y=1.08):
    """Bold panel letter placed in axes-fraction coordinates tightly to the axes."""
    ax.text(x, y, letter,
            transform=ax.transAxes,
            fontsize=16, fontweight="bold",
            va="bottom", ha="left",
            clip_on=False, color="black")

# 5. Composite Supplementary Fig. S6
def make_supp_figure(realization_results, all_time_series, metadata,
                     ts_key=("pseudofractal", 0)):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",  # Fix math symbol rendering
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.linewidth": 1.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "figure.dpi": 300,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    seed_colors = ['#BBD3EF', '#8AB1E0', '#5B8ECB', '#3569AE', '#164A8C']
    mean_color = '#D62728'
    x = np.arange(N_STATES)

    fig = plt.figure(figsize=(12.5, 7.4))
    gs = fig.add_gridspec(
        2, 3,
        height_ratios=[1.0, 0.72],
        hspace=0.42, wspace=0.18,
        left=0.07, right=0.985, top=0.91, bottom=0.09,
    )

    # Top row — panel a : order parameter across states
    axes_top = []
    for j in range(3):
        share = axes_top[0] if j > 0 else None
        axes_top.append(fig.add_subplot(gs[0, j], sharey=share))

    for ax, topology in zip(axes_top, TOPOLOGIES):
        subset = realization_results[realization_results["topology"] == topology]
        if subset.empty:
            ax.set_visible(False)
            continue

        state_params = _get_state_params(metadata, topology)

        # Individual seeds
        for c_idx, seed in enumerate(EXPECTED_SEEDS):
            seed_data = subset[subset["seed"] == seed].sort_values("state")
            if len(seed_data) != N_STATES:
                continue
            ax.plot(
                seed_data["state"].values,
                seed_data["R_mean"].values,
                color=seed_colors[c_idx], marker="o",
                markersize=3.5, linewidth=1.1, alpha=0.75,
                zorder=2, markeredgecolor="white", markeredgewidth=0.5,
            )

        # Mean ± SD across seeds
        stats = (subset.groupby("state")["R_mean"]
                 .agg(["mean", "std"])
                 .reindex(range(N_STATES)))

        ax.errorbar(
            x, stats["mean"].values, yerr=stats["std"].values,
            fmt="-o", color=mean_color,
            markerfacecolor=mean_color, markeredgecolor="white",
            markeredgewidth=1.2, markersize=7.0, linewidth=2.4,
            capsize=3.5, capthick=1.5, elinewidth=1.5,
            zorder=5,
        )

        # Format title (NGF-S1 -> NGF)
        topo_title = "NGF" if topology == "ngf_s1" else topology.capitalize()
        ax.set_title(f"{topo_title} complex", pad=10, fontweight="bold")

        # Two-line xticklabels: state name + (K2, K3)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"S{i}\n({k2:.1f}, {k3:.1f})"
             for i, (k2, k3) in enumerate(state_params)],
            fontsize=8.5,
        )
        ax.set_xlabel("Coupling state", labelpad=4)

        ax.set_ylim(-0.02, 1.05)
        ax.set_xlim(-0.4, N_STATES - 0.6)
        ax.set_yticks(np.arange(0.0, 1.01, 0.2))
        ax.grid(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Zoom-in inset for the random topology
        if topology == "random":
            # Shift top-right to avoid overlap with x-axis ticks, widen slightly for labels
            axins = ax.inset_axes([0.42, 0.15, 0.53, 0.42])

            # Set opaque background to prevent main plot lines penetrating
            axins.set_facecolor("white")
            axins.patch.set_zorder(10)

            for c_idx, seed in enumerate(EXPECTED_SEEDS):
                seed_data = subset[subset["seed"] == seed].sort_values("state")
                axins.plot(
                    seed_data["state"].values, seed_data["R_mean"].values,
                    color=seed_colors[c_idx], marker="o", markersize=3.0,
                    linewidth=1.0, alpha=0.85,
                    markeredgecolor="white", markeredgewidth=0.4,
                )
            axins.errorbar(
                x, stats["mean"].values, yerr=stats["std"].values,
                fmt="-o", color=mean_color, markersize=4.5, linewidth=1.6,
                capsize=2.5, capthick=1.2, elinewidth=1.2,
                zorder=5, markeredgecolor="white", markeredgewidth=1.0,
            )

            vals = subset["R_mean"].values
            ymin, ymax = float(vals.min()), float(vals.max())
            pad = max(1e-4, 0.12 * (ymax - ymin))
            axins.set_ylim(ymin - pad, ymax + pad)
            axins.set_xlim(-0.3, N_STATES - 0.7)
            axins.set_xticks(x)
            axins.set_xticklabels([f"S{i}" for i in range(N_STATES)], fontsize=7.5)
            axins.yaxis.set_major_locator(MaxNLocator(nbins=4))
            axins.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
            axins.tick_params(labelsize=7.5, pad=2)

            # Lighten borders, keep only left and bottom (zoom-in title removed)
            for sp in ("top", "right"):
                axins.spines[sp].set_visible(False)
            for sp in ("bottom", "left"):
                axins.spines[sp].set_color("0.5")
                axins.spines[sp].set_linewidth(0.8)

            axins.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5)

    axes_top[0].set_ylabel("Kuramoto order parameter  \(R\)")

    legend_handles = [
        Line2D([0], [0], color=mean_color, marker="o", markersize=7.0,
               markeredgecolor="white", linewidth=2.4,
               label="Mean ± SD across seeds"),
        Line2D([0], [0], color=seed_colors[2], alpha=0.9, linewidth=1.1,
               marker="o", markersize=3.5, markeredgecolor="white",
               label="Individual realization"),
    ]
    axes_top[0].legend(handles=legend_handles, frameon=False,
                       loc="lower right", fontsize=9)

    # Bottom row — panel b : instantaneous R(t)
    ax_ts = fig.add_subplot(gs[1, :])
    if ts_key not in all_time_series:
        raise ValueError(f"Time series for {ts_key} not available.")

    R_t = all_time_series[ts_key]
    meta = metadata[ts_key]
    time = np.arange(len(R_t)) * meta["dt"]

    for s in range(N_STATES):
        t0 = s * meta["state_duration"] * meta["dt"]
        t1 = (s + 1) * meta["state_duration"] * meta["dt"]
        ax_ts.axvspan(t0, t1,
                      color="#F3F5F9" if s % 2 == 0 else "#FFFFFF",
                      lw=0, zorder=0)
        if s > 0:
            ax_ts.axvline(t0, color="0.65", linestyle="--",
                          linewidth=0.8, alpha=0.7, zorder=1)

    ax_ts.plot(time, R_t, linewidth=1.6, color="#1F4E79", zorder=3)

    trans = ax_ts.get_xaxis_transform()
    for s in range(N_STATES):
        t_mid = (s + 0.5) * meta["state_duration"] * meta["dt"]
        k2 = float(meta["state_params"][s, 0])
        k3 = float(meta["state_params"][s, 1])
        ax_ts.text(
            t_mid, 1.02,
            f"S{s}  (\(K_2\)={k2:.1f}, \(K_3\)={k3:.1f})",
            transform=trans, ha="center", va="bottom",
            fontsize=9, color="0.25", fontweight="bold", clip_on=False,
        )

    ax_ts.set_xlabel("Time (simulation units)")
    ax_ts.set_ylabel("Kuramoto order parameter  \(R(t)\)")
    ax_ts.set_ylim(0.0, 1.05)
    ax_ts.set_xlim(0.0, time[-1])
    ax_ts.grid(False)
    ax_ts.spines["top"].set_visible(False)
    ax_ts.spines["right"].set_visible(False)

    _add_panel_letter(axes_top[0], "a", x=-0.15, y=1.08)
    _add_panel_letter(ax_ts, "b", x=-0.05, y=1.06)

    _save_figure(fig, "Supp_Fig_S6")
    if SHOW_FIGURES:
        plt.show()
    plt.close(fig)

# 6. Main
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    files = sorted(glob.glob(os.path.join(DATA_DIR, "kuramoto_*.npz")))
    if len(files) == 0:
        raise FileNotFoundError(f"No simulation files found in: {DATA_DIR}")

    all_window_results = []
    all_realization_results = []
    all_time_series = {}
    metadata = {}

    for file_path in files:
        print(f"Processing: {os.path.basename(file_path)}")
        R_t, window_df, realization_df, meta = analyze_one_simulation(file_path)
        all_window_results.append(window_df)
        all_realization_results.append(realization_df)
        key = (meta["topology"], meta["seed"])
        all_time_series[key] = R_t
        metadata[key] = meta

    window_results = pd.concat(all_window_results, ignore_index=True)
    realization_results = pd.concat(all_realization_results, ignore_index=True)

    # Completeness check
    print("\nSimulation summary:")
    for topology in TOPOLOGIES:
        subset = realization_results[realization_results["topology"] == topology]
        if subset.empty:
            print(f"WARNING: no realizations found for {topology}")
            continue

        seeds = sorted(subset["seed"].unique().tolist())
        N_val = int(subset["N"].iloc[0])
        print(f"{topology:15s}: N={N_val:3d}, "
              f"{len(seeds)} realizations, seeds={seeds}")

        if seeds != EXPECTED_SEEDS:
            print(f"WARNING: Unexpected seed set for {topology}: {seeds}")

        counts = subset.groupby("state")["seed"].nunique()
        if len(counts) != N_STATES or not np.all(counts == len(seeds)):
            raise ValueError(f"Incomplete state-level data for {topology}.")

    window_results.to_csv(
        os.path.join(OUT_DIR, "order_parameter_windows.csv"), index=False)
    realization_results.to_csv(
        os.path.join(OUT_DIR, "order_parameter_realizations.csv"), index=False)

    # Summary
    summary = (
        realization_results
        .groupby(["topology", "state"])["R_mean"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"mean": "R_mean", "std": "R_sd",
                         "count": "n_realizations"})
    )

    summary.to_csv(
        os.path.join(OUT_DIR, "order_parameter_summary.csv"), index=False)

    print("\nOrder parameter summary:")
    print(summary.to_string(index=False))

    make_supp_figure(realization_results, all_time_series, metadata, ts_key=TS_KEY)

    print("\nAll order parameter analyses completed.")
    print(f"Results saved to: {OUT_DIR}")

if __name__ == "__main__":
    main()