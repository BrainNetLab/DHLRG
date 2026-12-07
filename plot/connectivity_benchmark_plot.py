import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from core.utils import significance_star, nice_axis_limits

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"  # Fix math symbol rendering

BANDS = ["Gamma", "HFO"]
I_LIST = [20]
SPARSITY_LIST = [0.5, 0.6, 0.7, 0.8]
PALETTE = {"Real": "#665191", "Null": "#76A4B8"}

def aggregate_to_patient(df_sub):
    """
    Aggregate from window -> seizure -> patient using two-level averaging.
    Delta RHO is computed at the window level, then averaged up.
    """
    df_sub = df_sub.copy()
    df_sub["delta"] = df_sub["RHO_real"] - df_sub["RHO_null_mean"]

    df_seizure = (
        df_sub.groupby(["patient", "seizure", "sparsity"], as_index=False)
              .agg(delta=("delta", "mean"),
                   RHO_real=("RHO_real", "mean"),
                   RHO_null=("RHO_null_mean", "mean"))
    )
    df_patient = (
        df_seizure.groupby(["patient", "sparsity"], as_index=False)
                  .agg(delta=("delta", "mean"),
                       RHO_real=("RHO_real", "mean"),
                       RHO_null=("RHO_null", "mean"),
                       n_seizures=("seizure", "nunique"))
    )
    return df_patient

def wilcoxon_signed(diff):
    """One-sided Wilcoxon signed-rank test for diff > 0."""
    diff = np.asarray(diff, dtype=float)
    diff = diff[~np.isnan(diff)]
    if len(diff) < 5 or np.all(diff == 0):
        return np.nan
    try:
        _, p = wilcoxon(diff, alternative="greater")
        return float(p)
    except ValueError:
        return np.nan

def cliffs_delta(x, y=None):
    """Cliff's delta effect size. y=None corresponds to one-sample test against 0."""
    x = np.asarray(x, dtype=float)
    if y is None:
        y = np.zeros_like(x)
    else:
        y = np.asarray(y, dtype=float)
    n = len(x)
    if n == 0:
        return np.nan
    gt = np.sum(x[:, None] > y[None, :])
    lt = np.sum(x[:, None] < y[None, :])
    return (gt - lt) / (len(x) * len(y))


# 1. Figure 2: Sparsity sensitivity (Real vs Null boxplot)
def plot_sparsity_sensitivity(df_patient):
    df_long = []
    for sp in SPARSITY_LIST:
        sub = df_patient[df_patient["sparsity"] == sp]
        for _, row in sub.iterrows():
            df_long.append({"Sparsity": sp, "Group": "Real",
                            "RHO": row["RHO_real"], "Patient": row["patient"]})
            df_long.append({"Sparsity": sp, "Group": "Null",
                            "RHO": row["RHO_null"], "Patient": row["patient"]})
    df_long = pd.DataFrame(df_long)

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(data=df_long, x="Sparsity", y="RHO", hue="Group",
                palette=PALETTE, width=0.6, gap=0.25,
                linewidth=1.2, fliersize=0, ax=ax)

    for patch in ax.patches:
        patch.set_edgecolor("black")
        patch.set_linewidth(1.2)
    for line in ax.lines:
        line.set_color("black")
        line.set_linewidth(1.2)

    handles, labels = ax.get_legend_handles_labels()
    ax.legend_.remove()
    ax.legend(handles[:2], labels[:2], frameon=False,
              loc="upper right", ncol=2, fontsize=16, handlelength=1.2)

    # Extract x positions from the box patch vertices
    box_centers = {}
    for k, patch in enumerate(ax.patches[:len(SPARSITY_LIST) * 2]):
        verts = patch.get_path().vertices[:, 0]
        xl, xr = np.min(verts), np.max(verts)
        box_centers[(k // 2, k % 2)] = ((xl + xr) / 2, (xr - xl) / 2)

    # Draw scatter points with jitter
    rng = np.random.default_rng(42)
    for sp_idx, sp in enumerate(SPARSITY_LIST):
        sub = df_patient[df_patient["sparsity"] == sp].sort_values("patient")
        if len(sub) == 0:
            continue
        for g_idx, key in enumerate(["RHO_real", "RHO_null"]):
            x_c, x_h = box_centers.get((sp_idx, g_idx), (sp_idx, 0.15))
            x_j = x_c + rng.uniform(-x_h * 0.55, x_h * 0.55, len(sub))
            ax.scatter(x_j, sub[key].values, s=16,
                       facecolors="white", edgecolors="black",
                       linewidths=0.6, zorder=3)

    # Paired Wilcoxon test (independent test per sparsity)
    rows = []
    for sp in SPARSITY_LIST:
        sub = df_patient[df_patient["sparsity"] == sp].sort_values("patient")
        diff = sub["RHO_real"].values - sub["RHO_null"].values
        p = wilcoxon_signed(diff)
        rows.append({
            "sparsity": sp,
            "n_patients": len(sub),
            "RHO_real_median": float(np.median(sub["RHO_real"])),
            "RHO_null_median": float(np.median(sub["RHO_null"])),
            "delta_median": float(np.median(diff)),
            "delta_mean": float(np.mean(diff)),
            "p_one_sided": p,
            "cliffs_delta": float(cliffs_delta(diff)),
        })
    stats_df = pd.DataFrame(rows)

    # Annotate significance (uncorrected p-values)
    max_real = df_long[df_long["Group"] == "Real"]["RHO"].max()
    y_range = df_long["RHO"].max() - df_long["RHO"].min()
    base_y = max_real + y_range * 0.18
    bar_h = y_range * 0.02
    for i, p in enumerate(stats_df["p_one_sided"]):
        if np.isnan(p):
            continue
        s = significance_star(p)
        x1, x2 = i - 0.2, i + 0.2
        ax.plot([x1, x1, x2, x2], [base_y, base_y, base_y, base_y],
                lw=1.2, c="black")
        ax.text((x1 + x2) / 2, base_y + bar_h * 0.01, s,
                ha="center", va="bottom", fontsize=16, fontweight="bold")

    ax.set_xlabel("")
    ax.set_xticks(range(len(SPARSITY_LIST)))
    ax.set_xticklabels([f"{x:.1f}" for x in SPARSITY_LIST], fontsize=16)

    ymin, ymax_tick, yticks = nice_axis_limits(df_long["RHO"].values, max_ticks=4)
    y_top = base_y + bar_h * 2
    ax.set_ylim(ymin - 0.05, max(ymax_tick, y_top))
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{y:g}" for y in yticks], fontsize=16)
    ax.set_ylabel("RHO", fontsize=18)

    ax.tick_params(direction="out", length=4, width=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.close()

    return stats_df

# 2. Figure S: Delta RHO vs sparsity (selection rationale)
def plot_delta_vs_sparsity(all_quantiles, chosen_sparsity=0.6):
    """
    Single-panel line plot overlaying Gamma and HFO.
    - Highlight peak and annotate value
    - Vertical dashed line indicating the main selection threshold
    - Y-axis limits handled by core.utils.nice_axis_limits
    """
    bands_order = ["Gamma", "HFO"]
    band_colors = {"Gamma": "#665191", "HFO": "#76A4B8"}
    band_markers = {"Gamma": "o", "HFO": "o"}

    fig, ax = plt.subplots(figsize=(6, 4))

    # First collect all IQR upper bounds across bands to determine y-axis limits
    all_y_upper = []
    for band in bands_order:
        df = all_quantiles.get(band)
        if df is None or df.empty:
            continue
        all_y_upper.append(df["delta_q75"].values)

    # Plot each band curve
    for band in bands_order:
        df = all_quantiles.get(band)
        if df is None or df.empty:
            continue

        x = df["sparsity"].values
        y = df["delta_median"].values
        y_lo = df["delta_q25"].values
        y_hi = df["delta_q75"].values

        # IQR shading
        ax.fill_between(x, y_lo, y_hi, color=band_colors[band], alpha=0.18, zorder=1)
        # Main line
        ax.plot(x, y,
                marker=band_markers[band],
                color=band_colors[band],
                lw=2.0, ms=9,
                markeredgecolor="black", markeredgewidth=0.8,
                label=band, zorder=3)

        # Highlight peak
        peak_idx = int(np.argmax(y))
        ax.annotate(f"{y[peak_idx]:.3f}",
                    xy=(x[peak_idx], y[peak_idx]),
                    xytext=(18, 12), textcoords="offset points",
                    ha="center", fontsize=10, fontweight="bold",
                    color="black")

    # Vertical dashed line for main selection threshold
    ax.axvline(chosen_sparsity, color="red", ls="--", lw=1.2, alpha=0.7, zorder=2)

    # X-axis setup
    x_ticks = [0.5, 0.6, 0.7, 0.8]
    ax.set_xticks(x_ticks)
    ax.set_xticklabels([f"{s:.1f}" for s in x_ticks], fontsize=14)
    ax.set_xlim(min(x_ticks) - 0.05, max(x_ticks) + 0.05)

    # Y-axis setup via nice_axis_limits
    if all_y_upper:
        all_y_upper_arr = np.concatenate(all_y_upper)
        ymin, ymax, yticks = nice_axis_limits(all_y_upper_arr, max_ticks=5)
        ax.set_ylim(ymin, ymax)
        ax.set_yticks(yticks)
        ax.set_yticklabels([f"{v:g}" for v in yticks], fontsize=14)

    ax.set_ylabel(r"\(\Delta\)RHO (Real \(-\) Null, median)", fontsize=16)

    # Legend
    ax.legend(frameon=False, loc="upper right", fontsize=14, handlelength=1.5)

    # Styling
    ax.tick_params(direction="out", length=4, width=0.8, labelsize=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.close()


def compute_patient_delta_quantiles(df_patient, band):
    """Compute patient-level Delta RHO median/q25/q75 under each sparsity."""
    rows = []
    for sp in SPARSITY_LIST:
        sub = df_patient[df_patient["sparsity"] == sp]
        d = sub["delta"].values
        rows.append({
            "sparsity": sp,
            "delta_median": float(np.median(d)),
            "delta_q25": float(np.percentile(d, 25)),
            "delta_q75": float(np.percentile(d, 75)),
        })
    return pd.DataFrame(rows)

# 3. Main
if __name__ == "__main__":
    csv_path = "../results/connectivity_benchmark/RHO_Null_Model_All.csv"
    save_dir = "../figures"
    os.makedirs(save_dir, exist_ok=True)

    df = pd.read_csv(csv_path)

    all_stats = {}
    all_quantiles = {}

    for I in I_LIST:
        for band in BANDS:
            sub = df[(df["I"] == I) & (df["band"] == band)].copy()
            sub = sub[sub["swap_success_rate"] > 0]
            sub = sub.dropna(subset=["RHO_real", "RHO_null_mean"])
            if len(sub) == 0:
                print(f"[SKIP] I={I}, {band}")
                continue

            df_patient = aggregate_to_patient(sub)
            print(f"[INFO] {band} I={I}: {df_patient['patient'].nunique()} patients, "
                  f"{df_patient['n_seizures'].sum()} seizures")

            stats_df = plot_sparsity_sensitivity(df_patient)
            quant_df = compute_patient_delta_quantiles(df_patient, band)

            stats_df["band"] = band
            all_stats[band] = stats_df
            all_quantiles[band] = quant_df

            print(f"\n=== {band} I={I} ===")
            print(stats_df.to_string(index=False))
            print()

        if all_quantiles:
            plot_delta_vs_sparsity(all_quantiles)

    if all_stats:
        combined = pd.concat(all_stats.values(), ignore_index=True)
        combined.to_csv(os.path.join(save_dir, "sparsity_sensitivity_stats.csv"),
                        index=False)
        print("\nStats saved to sparsity_sensitivity_stats.csv")