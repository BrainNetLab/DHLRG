import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
from scipy.stats import wilcoxon
from core.utils import nice_axis_limits

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['xtick.major.width'] = 1.2
plt.rcParams['ytick.major.width'] = 1.2
plt.rcParams['mathtext.fontset'] = 'dejavusans'

OP_ORDER = ["cross_01", "multiorder_node", "cross_12", "hodge_1"]
OP_LABEL = {
    "cross_01": r"$\mathbf{L}^{\times}_{(0,1)}$",
    "multiorder_node": "Multiorder",
    "cross_12": r"$\mathbf{L}^{\times}_{(1,2)}$",
    "hodge_1": "Hodge",
}
BAND_ORDER = ["Gamma", "HFO"]
PERIOD_ORDER = ["Pre", "Ictal", "Post"]
BAND_COLORS = {"Gamma": "#665191", "HFO": "#76A4B8"}
PERIOD_COLORS = {"Pre": "#2F4B7C", "Ictal": "#fea600", "Post": "#a20655"}

MIN_PAIRS = 5
N_FIRST_SEIZURES = 2
SIP_POSITIVE_ONLY = True  # consistent with the original analysis

def load_and_filter_data(summary_path, curves_path, n_first=2):
    print(f"[info] Loading summary: {summary_path}")
    df_summary = pd.read_csv(summary_path)

    required_summary_cols = {"patient", "seizure", "operator", "band", "period", "SIP"}
    missing = required_summary_cols - set(df_summary.columns)
    if missing:
        raise ValueError(f"Missing columns in spectral_summary.csv: {missing}")

    if n_first and n_first > 0:
        ranks = df_summary.groupby("patient", observed=True)["seizure"].rank(method="dense")
        df_summary = df_summary.loc[ranks <= n_first].reset_index(drop=True)

    df_curves = None
    if curves_path and os.path.exists(curves_path):
        print(f"[info] Loading curves: {curves_path}")
        df_curves = pd.read_csv(curves_path)

        required_curve_cols = {"patient", "seizure", "operator", "band", "period", "tau", "C"}
        missing = required_curve_cols - set(df_curves.columns)
        if missing:
            raise ValueError(f"Missing columns in spectral_curves.csv: {missing}")

        if n_first and n_first > 0:
            ranks_c = df_curves.groupby("patient", observed=True)["seizure"].rank(method="dense")
            df_curves = df_curves.loc[ranks_c <= n_first].reset_index(drop=True)

    print(f"[info] Summary rows: {len(df_summary)}")
    print(f"[info] Patients: {df_summary['patient'].nunique()}")
    print(f"[info] Seizures: {df_summary[['patient', 'seizure']].drop_duplicates().shape[0]}")
    return df_summary, df_curves

def aggregate_curves(df):
    """Aggregate spectral curves to mean and quartiles."""
    if df is None or df.empty:
        return pd.DataFrame()

    data = df.copy()
    data["tau"] = data["tau"].round(6)
    g = data.groupby(["operator", "period", "band", "tau"], observed=True)["C"]
    agg = g.agg(
        mean="mean",
        q25=lambda s: s.quantile(0.25),
        q75=lambda s: s.quantile(0.75),
    ).reset_index()
    return agg

def aggregate_sip_to_patient(df_sub):
    """
    Two-level aggregation: window -> seizure -> patient.
    The patient is the statistical unit in subsequent analyses.
    """
    if df_sub is None or df_sub.empty:
        return pd.DataFrame(columns=["patient", "operator", "band", "period", "SIP", "n_seizures"])

    df_seizure = (
        df_sub.groupby(
            ["patient", "seizure", "operator", "band", "period"],
            as_index=False, observed=True,
        ).agg(SIP=("SIP", "mean"))
    )
    df_patient = (
        df_seizure.groupby(
            ["patient", "operator", "band", "period"],
            as_index=False, observed=True,
        ).agg(SIP=("SIP", "mean"), n_seizures=("seizure", "nunique"))
    )
    return df_patient

def prepare_patient_level_data(df_summary):
    """Prepare patient-level SIP estimates for all analyses."""
    data = df_summary.copy()
    if SIP_POSITIVE_ONLY:
        data = data[data["SIP"] > 0].copy()
    return aggregate_sip_to_patient(data)

def benjamini_hochberg(p_values):
    """
    Benjamini-Hochberg FDR correction.
    NaN values are excluded from correction and remain NaN.
    """
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full(p_values.shape, np.nan, dtype=float)
    valid_mask = np.isfinite(p_values)
    p_valid = p_values[valid_mask]
    if len(p_valid) == 0:
        return adjusted

    n = len(p_valid)
    order = np.argsort(p_valid)
    sorted_p = p_valid[order]
    ranks = np.arange(1, n + 1)
    sorted_adjusted = sorted_p * n / ranks
    # Enforce monotonicity
    sorted_adjusted = np.minimum.accumulate(sorted_adjusted[::-1])[::-1]
    sorted_adjusted = np.clip(sorted_adjusted, 0, 1)

    adjusted_valid = np.empty(n, dtype=float)
    adjusted_valid[order] = sorted_adjusted
    adjusted[valid_mask] = adjusted_valid
    return adjusted

def p_to_stars(p_value):
    """Convert an adjusted p value to significance stars."""
    if not np.isfinite(p_value):
        return ""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return ""

def compute_wilcoxon_statistics(df_patient):
    """
    Paired Wilcoxon signed-rank tests (Gamma vs HFO) per operator and period.
    BH-FDR correction is applied across all valid tests.
    """
    records = []
    for period in PERIOD_ORDER:
        for op in OP_ORDER:
            sub = df_patient[
                (df_patient["period"] == period) &
                (df_patient["operator"] == op)
                ].copy()
            pivot = sub.pivot_table(index="patient", columns="band", values="SIP", aggfunc="mean")

            if "Gamma" in pivot.columns and "HFO" in pivot.columns:
                paired = pivot[["Gamma", "HFO"]].dropna()
            else:
                paired = pd.DataFrame(columns=["Gamma", "HFO"])

            n_pairs = len(paired)
            p_value, statistic = np.nan, np.nan

            if n_pairs >= MIN_PAIRS:
                diff = paired["Gamma"].to_numpy() - paired["HFO"].to_numpy()
                # Special case: all paired differences are exactly zero
                if np.allclose(diff, 0):
                    statistic, p_value = 0.0, 1.0
                else:
                    try:
                        result = wilcoxon(
                            paired["Gamma"], paired["HFO"],
                            alternative="two-sided",
                            zero_method="wilcox",
                            method="auto",
                        )
                        statistic, p_value = result.statistic, result.pvalue
                    except ValueError as exc:
                        print(f"[warning] Wilcoxon failed: {period}, {op}: {exc}")

            records.append({
                "period": period, "operator": op,
                "n_pairs": n_pairs,
                "wilcoxon_statistic": statistic,
                "p_raw": p_value,
            })

    stats = pd.DataFrame(records)
    stats["p_fdr"] = benjamini_hochberg(stats["p_raw"].to_numpy())
    stats["significance"] = stats["p_fdr"].apply(p_to_stars)
    return stats

def plot_paper_sip_boxplot_single(df_patient, period, wilcoxon_stats, out_path):
    """
    Plot patient-level SIP distributions for one period.
    Each dot is one patient; stars use BH-FDR-adjusted p values.
    """
    sub_period = df_patient[df_patient["period"] == period].copy()
    if sub_period.empty:
        print(f"[warning] No patient-level SIP data for {period}")
        return

    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)

    sns.boxplot(
        data=sub_period, x="operator", y="SIP", hue="band",
        order=OP_ORDER, hue_order=BAND_ORDER,
        palette=BAND_COLORS, width=0.6, gap=0.2,
        linewidth=1.2, fliersize=0, ax=ax,
    )

    # Black outlines for boxes and whiskers
    for patch in ax.patches:
        patch.set_edgecolor("black")
        patch.set_linewidth(1.2)
    for line in ax.lines:
        line.set_color("black")
        line.set_linewidth(1.2)

    # Patient-level scatter points
    box_centers = {}
    for k, patch in enumerate(ax.patches[:len(OP_ORDER) * 2]):
        verts = patch.get_path().vertices[:, 0]
        xl, xr = np.min(verts), np.max(verts)
        box_centers[(k // 2, k % 2)] = ((xl + xr) / 2, (xr - xl) / 2)

    rng = np.random.default_rng(42)
    for op_idx, op in enumerate(OP_ORDER):
        for g_idx, band in enumerate(BAND_ORDER):
            sub_pt = sub_period[(sub_period["operator"] == op) & (sub_period["band"] == band)]
            if sub_pt.empty:
                continue
            x_c, x_h = box_centers.get((op_idx, g_idx), (op_idx, 0.15))
            # Increase jitter width slightly for better spread
            x_j = x_c + rng.uniform(-x_h * 0.7, x_h * 0.7, len(sub_pt))

            ax.scatter(
                x_j, sub_pt["SIP"].to_numpy(), s=25,
                facecolors="white", edgecolors="black",
                linewidths=1.0, zorder=3,
            )

    # Legend
    handles, labels = ax.get_legend_handles_labels()
    if ax.legend_ is not None:
        ax.legend_.remove()

    seen, final_handles, final_labels = set(), [], []
    for handle, label in zip(handles, labels):
        if label in BAND_ORDER and label not in seen:
            seen.add(label)
            final_handles.append(handle)
            final_labels.append(label)
    if final_handles:
        ax.legend(
            final_handles, final_labels,
            frameon=False, loc="upper right",
            ncol=2, fontsize=16, handlelength=1.2,
        )

    # FDR-adjusted paired Wilcoxon annotations
    y_values = sub_period["SIP"].to_numpy()
    ymin, ymax_tick, yticks = nice_axis_limits(y_values, max_ticks=4)

    data_min = np.nanmin(y_values)
    data_max = np.nanmax(y_values)
    y_range = data_max - data_min
    if not np.isfinite(y_range) or y_range <= 0:
        y_range = max(abs(data_max), 1.0)

    # Unified bracket height based on global maximum for alignment
    bar_y = data_max + y_range * 0.3
    bar_h = y_range * 0.05

    for op_idx, op in enumerate(OP_ORDER):
        stat_row = wilcoxon_stats[
            (wilcoxon_stats["period"] == period) &
            (wilcoxon_stats["operator"] == op)
            ]

        if stat_row.empty:
            stars = "ns"
        else:
            row = stat_row.iloc[0]
            p_adj, stars = row["p_fdr"], row["significance"]
            if not stars:
                stars = "ns"  # mark non-significant as 'ns'

        x1, x2 = op_idx - 0.25, op_idx + 0.25
        ax.plot([x1, x1, x2, x2],
                [bar_y, bar_y + bar_h, bar_y + bar_h, bar_y],
                lw=1.2, c="black", zorder=4)

        # Font size for 'ns' is slightly smaller to fit better
        ax.text((x1 + x2) / 2, bar_y + bar_h, stars,
                ha="center", va="bottom", fontsize=16 if stars == "ns" else 16)

    # Add padding above brackets for labels
    y_top = max(ymax_tick, bar_y + bar_h * 4)
    ax.set_ylim(ymin, y_top)
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{y:g}" for y in yticks], fontsize=16)
    ax.set_ylabel("SIP", fontsize=20)
    ax.set_xlabel("")
    ax.set_xticks(np.arange(len(OP_ORDER)))
    ax.set_xticklabels([OP_LABEL[op] for op in OP_ORDER], fontsize=16)
    ax.tick_params(direction="out", length=4, width=1.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out_path}")

def compute_operator_correlations(df_patient, period, band, min_patients=MIN_PAIRS):
    """
    Operator-wise Spearman correlations for one (period, band).
    Patients are independent units; complete cases across the four operators.
    """
    sub = df_patient[
        (df_patient["period"] == period) &
        (df_patient["band"] == band)
        ].copy()

    pivot = sub.pivot_table(index="patient", columns="operator", values="SIP", aggfunc="mean")
    pivot = pivot.reindex(columns=OP_ORDER).dropna(subset=OP_ORDER, how="any")
    n_patients = len(pivot)

    if n_patients >= min_patients:
        corr = pivot.corr(method="spearman")
    else:
        corr = pd.DataFrame(np.nan, index=OP_ORDER, columns=OP_ORDER)
    return corr, n_patients

def plot_paper_corr_heatmap(df_patient, period, out_path, csv_dir=None):
    """
    Plot two separate Spearman correlation matrices (Gamma and HFO),
    both using patient-level SIP estimates.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    labels = [OP_LABEL[op] for op in OP_ORDER]

    for ax, band in zip(axes, BAND_ORDER):
        corr, n_patients = compute_operator_correlations(df_patient, period, band)

        sns.heatmap(
            corr, cmap="Blues_r", vmin=-1, vmax=1,
            annot=True, fmt=".2f", square=True, ax=ax,
            linewidths=1.5, linecolor="white",
            mask=corr.isna(), cbar=True,
            cbar_kws={
                "shrink": 0.72, "aspect": 20, "pad": 0.03,
                "ticks": [-1.0, -0.5, 0.0, 0.5, 1.0],
            },
            annot_kws={"size": 13, "weight": "bold"},
        )

        ax.set_title(f"{band}", fontsize=18, fontweight="bold", pad=12)
        ax.set_xticklabels(labels, fontsize=12, fontweight="bold", rotation=45, ha="right")
        ax.set_yticklabels(labels, fontsize=12, fontweight="bold", rotation=0)
        ax.set_xlabel("")
        ax.set_ylabel("")

        cbar = ax.collections[0].colorbar
        cbar.ax.tick_params(labelsize=11)
        cbar.set_label("Spearman ρ", fontsize=13, labelpad=10)

        if csv_dir is not None:
            csv_path = os.path.join(csv_dir, f"Spearman_{period}_{band}.csv")
            corr.to_csv(csv_path)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out_path}")

def plot_paper_curves(agg, out_path, title_suffix=""):
    if agg is None or agg.empty:
        print("[warning] No curve data available.")
        return

    fig, axes = plt.subplots(2, 4, figsize=(22, 8.5), sharex=True, sharey=False)

    for i, band in enumerate(BAND_ORDER):
        for j, op in enumerate(OP_ORDER):
            ax = axes[i, j]
            sub = agg[(agg["band"] == band) & (agg["operator"] == op)]
            if sub.empty:
                continue

            # Draw Pre/Post first so Ictal sits on top
            for period in ["Pre", "Post", "Ictal"]:
                s = sub[sub["period"] == period].sort_values("tau")
                if s.empty:
                    continue
                color = PERIOD_COLORS[period]
                zorder = 5 if period == "Ictal" else 3
                ax.plot(s["tau"], s["mean"], color=color, linestyle="-",
                        lw=1.8, alpha=0.95, zorder=zorder)
                ax.fill_between(s["tau"], s["q25"], s["q75"],
                                color=color, alpha=0.15, zorder=2)

            ax.set_xscale("log")
            ax.set_xlim(1e-3, 1e3)

            y_vals = sub["q75"].dropna().values
            if len(y_vals) > 0:
                ymin, ymax_tick, yticks = nice_axis_limits(y_vals, max_ticks=4)
                ax.set_yticks(yticks)
                ax.set_ylim(0, ymax_tick)

            ax.set_xlabel(r"$\tau$", fontsize=18)
            ax.set_ylabel(r"$C$", fontsize=18, fontweight="bold")

            if j == 0:
                ax.text(-0.25, 0.5, band, transform=ax.transAxes, fontsize=22,
                        color="black", va="center", ha="right", rotation=90)

            if i == 0:
                ax.set_title(OP_LABEL[op], fontsize=20, pad=10)

            ax.tick_params(axis="x", labelsize=16, width=1.2, length=6)
            ax.tick_params(axis="y", labelsize=16, width=1.2, length=6)
            sns.despine(ax=ax, top=True, right=True, trim=True)

    legend_elements = [
        Line2D([0], [0], color=PERIOD_COLORS["Pre"], lw=2.5, label="Pre"),
        Line2D([0], [0], color=PERIOD_COLORS["Ictal"], lw=2.5, label="Ictal"),
        Line2D([0], [0], color=PERIOD_COLORS["Post"], lw=2.5, label="Post"),
    ]
    fig.legend(handles=legend_elements, loc="upper center", bbox_to_anchor=(0.5, 1.02),
               ncol=3, frameon=False, fontsize=20)
    plt.subplots_adjust(top=0.85, bottom=0.1, left=0.08, right=0.98, wspace=0.3, hspace=0.25)

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out_path}")

if __name__ == "__main__":
    in_dir = r"../results/laplacian_experiment"
    out_dir = r"../figures/laplacian_experiment"
    single_dir = os.path.join(out_dir, "individual_seizures")
    stats_dir = os.path.join(out_dir, "statistics")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(single_dir, exist_ok=True)
    os.makedirs(stats_dir, exist_ok=True)

    summary_path = os.path.join(in_dir, "spectral_summary.csv")
    curves_path = os.path.join(in_dir, "spectral_curves.csv")

    # 1. Load data
    print(f"[info] Loading data (n_first={N_FIRST_SEIZURES})...")
    df_summary, df_curves = load_and_filter_data(summary_path, curves_path, n_first=N_FIRST_SEIZURES)

    # 2. Patient-level SIP aggregation
    print("[info] Aggregating SIP to patient level...")
    df_patient = prepare_patient_level_data(df_summary)
    patient_csv = os.path.join(stats_dir, "Patient_level_SIP.csv")
    df_patient.to_csv(patient_csv, index=False)
    print(f"[saved] {patient_csv}")

    # 3. Wilcoxon tests with global BH-FDR correction
    print("[info] Computing patient-level paired Wilcoxon tests...")
    wilcoxon_stats = compute_wilcoxon_statistics(df_patient)
    stats_path = os.path.join(stats_dir, "Wilcoxon_Gamma_vs_HFO_FDR.csv")
    wilcoxon_stats.to_csv(stats_path, index=False)
    print(f"[saved] {stats_path}")
    print("\n[Wilcoxon results]")
    print(wilcoxon_stats.to_string(index=False))

    # 4. Individual seizure curves and group-average curves
    if df_curves is not None and not df_curves.empty:
        print("[info] Plotting individual seizure curves...")
        seizures = (
            df_curves[["patient", "seizure"]].drop_duplicates().sort_values(["patient", "seizure"])
        )
        total_sz = len(seizures)
        print(f"[info] Found {total_sz} unique seizures.")

        for idx, row in enumerate(seizures.itertuples(index=False), 1):
            pid, sz = row.patient, row.seizure
            sub_curves = df_curves[
                (df_curves["patient"] == pid) & (df_curves["seizure"] == sz)
                ]
            agg_single = aggregate_curves(sub_curves)

            try:
                patient_label = f"P{int(pid):03d}"
            except (ValueError, TypeError):
                patient_label = f"P{pid}"
            try:
                seizure_label = f"SZ{int(sz):02d}"
            except (ValueError, TypeError):
                seizure_label = f"SZ{sz}"

            out_path = os.path.join(
                single_dir, f"Fig1_Curves_{patient_label}_{seizure_label}.png"
            )
            plot_paper_curves(
                agg_single, out_path,
                title_suffix=f" — {patient_label}, {seizure_label}",
            )
            if idx % 5 == 0 or idx == total_sz:
                print(f"  -> Progress: {idx}/{total_sz}")

        print("[info] Plotting group-average curves...")
        agg_all = aggregate_curves(df_curves)
        plot_paper_curves(agg_all, os.path.join(out_dir, "Fig1_Curves_GroupAverage.png"))

    # 5. Patient-level SIP boxplots
    print("[info] Plotting patient-level SIP boxplots...")
    for period in PERIOD_ORDER:
        print(f"[info] Plotting boxplot for {period}...")
        out_box = os.path.join(out_dir, f"Fig2a_SIP_Boxplot_{period}.png")
        plot_paper_sip_boxplot_single(df_patient, period, wilcoxon_stats, out_box)

    # 6. Separate Gamma/HFO correlation matrices
    print("[info] Plotting separate Gamma/HFO correlation matrices...")
    for period in PERIOD_ORDER:
        print(f"[info] Plotting correlation matrices for {period}...")
        out_heatmap = os.path.join(out_dir, f"Fig2b_Corr_Heatmap_{period}.png")
        plot_paper_corr_heatmap(df_patient, period, out_heatmap, csv_dir=stats_dir)

    print("\n[done] All plots and statistics generated successfully.")