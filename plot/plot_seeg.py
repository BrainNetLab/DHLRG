"""
Composite: Multi-condition analysis across bands and Laplacians.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import wilcoxon, gaussian_kde

# 1. Global configuration
RES_DIR = "../results/supernode_multiscale_analysis"
OUT_DIR = "../figures/Fig6"
os.makedirs(OUT_DIR, exist_ok=True)

RG_STEP = 2
NULL_SCHEME = "global"
ZONES = ["EZ", "PZ", "NIZ"]
STAGES = ["Pre", "Ictal", "Post"]

# Use the specified new color palette
COLORS = {"EZ": "#E37973", "PZ": "#90B3DD", "NIZ": "#64B970"}
SQRT3 = np.sqrt(3.0)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "axes.unicode_minus": False,
    "axes.linewidth": 1.5,
    "font.size": 20,
    "axes.labelsize": 22,
    "axes.titlesize": 22,
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
    "legend.fontsize": 20,
    "xtick.major.width": 1.5,
    "ytick.major.width": 1.5,
    "xtick.major.size": 6,
    "ytick.major.size": 6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

# 2. Data loading
def load_data_a(band, lap):
    path_a = os.path.join(RES_DIR, "patient_level_metrics.csv")
    df_a = pd.read_csv(path_a)
    df_a = df_a[
        (df_a["band"] == band) &
        (df_a["lap"].astype(str).str.zfill(2) == lap) &
        (df_a["rg_step"] == RG_STEP) &
        (df_a["null_scheme"] == NULL_SCHEME)
        ].copy()

    metrics = [f"zone_affiliation_entropy_{z}" for z in ZONES]
    df_a = df_a[df_a["metric"].isin(metrics)].copy()
    df_a["Zone"] = df_a["metric"].str.replace("zone_affiliation_entropy_", "")
    df_a["delta"] = df_a["observed"] - df_a["null_mean"]
    df_a["stage"] = pd.Categorical(df_a["stage"], categories=STAGES, ordered=True)
    df_a["Zone"] = pd.Categorical(df_a["Zone"], categories=ZONES, ordered=True)
    return df_a

def load_data_b(band, lap):
    path_b = os.path.join(RES_DIR, "supernode_composition.csv.gz")
    if not os.path.exists(path_b):
        path_b = os.path.join(RES_DIR, "supernode_composition.csv")

    df_b = pd.read_csv(path_b)
    df_b = df_b[
        (df_b["band"] == band) &
        (df_b["lap"].astype(str).str.zfill(2) == lap) &
        (df_b["rg_step"] == RG_STEP)
        ].copy()

    df_b = df_b.groupby(["patient", "stage", "dominant_zone"], as_index=False)[["n_EZ", "n_PZ", "n_NIZ"]].mean()
    df_b["total"] = df_b["n_EZ"] + df_b["n_PZ"] + df_b["n_NIZ"]
    df_b = df_b[df_b["total"] > 0].copy()
    df_b["p_EZ"] = df_b["n_EZ"] / df_b["total"]
    df_b["p_PZ"] = df_b["n_PZ"] / df_b["total"]
    df_b["p_NIZ"] = df_b["n_NIZ"] / df_b["total"]

    if len(df_b) > 1500:
        rng = np.random.default_rng(42)
        df_b = df_b.iloc[rng.choice(len(df_b), 1500, replace=False)].copy()

    df_b["stage"] = pd.Categorical(df_b["stage"], categories=STAGES, ordered=True)
    return df_b

# 3. Helper functions
def paired_wilcoxon_p(df, stage, z1, z2):
    s1 = df[(df["stage"] == stage) & (df["Zone"] == z1)].set_index("patient")["delta"]
    s2 = df[(df["stage"] == stage) & (df["Zone"] == z2)].set_index("patient")["delta"]
    common = s1.index.intersection(s2.index)
    if len(common) < 3:
        return np.nan

    x, y = s1.loc[common].to_numpy(float), s2.loc[common].to_numpy(float)
    if np.allclose(x, y):
        return np.nan

    try:
        _, p = wilcoxon(x, y, alternative="two-sided")
        return float(p)
    except Exception:
        return np.nan

def get_stars(p):
    if not np.isfinite(p):
        return "ns"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"

def _half_violin(ax, x_center, vals, color):
    vals = vals[np.isfinite(vals)]
    if len(vals) < 5:
        return

    kde = gaussian_kde(vals)
    y_grid = np.linspace(vals.min(), vals.max(), 100)
    density = kde(y_grid)
    density = density / density.max() * 0.08
    ax.fill_betweenx(y_grid, x_center - density, x_center, color=color, alpha=0.65, lw=0)

def _box_on_half(ax, x_center, vals):
    vals = vals[np.isfinite(vals)]
    if len(vals) < 3:
        return

    ax.boxplot(
        [vals], positions=[x_center + 0.06], widths=0.04, vert=True,
        patch_artist=True, showfliers=False,
        boxprops=dict(facecolor='white', edgecolor='black', lw=1.0),
        whiskerprops=dict(color='black', lw=1.0),
        capprops=dict(color='black', lw=1.0),
        medianprops=dict(color='black', lw=1.5)
    )

def _tri_to_xy(p_top, p_left, p_right):
    return p_right + 0.5 * p_top, p_top * SQRT3 / 2.0

# 4. Core drawing logic
def draw_box_panel(ax, df, title):
    offsets = np.array([-0.25, 0.0, 0.25])
    rng = np.random.default_rng(7)

    if df.empty:
        ax.set_visible(False)
        return

    y_all = df["delta"].dropna().to_numpy(float)
    y_min, y_max = y_all.min(), y_all.max()
    y_range = y_max - y_min
    y_pad = 0.20 * y_range

    for i, stage in enumerate(STAGES):
        for j, zone in enumerate(ZONES):
            sub = df[(df["stage"] == stage) & (df["Zone"] == zone)]["delta"].dropna().to_numpy(float)
            if len(sub) < 3:
                continue
            x = i + offsets[j]

            _half_violin(ax, x, sub, COLORS[zone])
            _box_on_half(ax, x, sub)

            jitter = rng.uniform(-0.02, 0.02, len(sub))
            ax.scatter(
                x + jitter, sub, s=20, facecolor=COLORS[zone], edgecolor="white",
                lw=0.5, alpha=0.85, zorder=5
            )

    # Significance annotations
    y_current = y_max + y_pad * 0.2
    for i, stage in enumerate(STAGES):
        p = paired_wilcoxon_p(df, stage, "EZ", "NIZ")
        x1, x2 = i + offsets[0], i + offsets[2]
        ax.plot(
            [x1, x1, x2, x2],
            [y_current, y_current + 0.02 * y_range, y_current + 0.02 * y_range, y_current],
            color="black", lw=1.2, zorder=6
        )
        ax.text(
            (x1 + x2) / 2, y_current + 0.04 * y_range, get_stars(p),
            ha="center", va="bottom", fontsize=22, fontweight="bold"
        )
        y_current += 0.15 * y_range

    ax.set_xticks(np.arange(len(STAGES)))
    ax.set_xticklabels(STAGES, fontsize=24)
    ax.set_xlim(-0.5, len(STAGES) - 0.5)
    ax.set_ylim(y_min - y_pad * 0.5, y_current)
    ax.set_title(title, fontsize=22, pad=15)
    ax.set_ylabel("")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

def draw_ternary_single(ax, sub_df, stage_name):
    v_top, v_left, v_right = (0.5, SQRT3 / 2), (0, 0), (1, 0)

    for p, q in [(v_left, v_right), (v_left, v_top), (v_right, v_top)]:
        ax.plot([p[0], q[0]], [p[1], q[1]], color="#333333", lw=1.5)

    for f in (0.25, 0.5, 0.75):
        for pairs in [
            (_tri_to_xy(f, 1 - f, 0), _tri_to_xy(f, 0, 1 - f)),
            (_tri_to_xy(1 - f, f, 0), _tri_to_xy(0, f, 1 - f)),
            (_tri_to_xy(1 - f, 0, f), _tri_to_xy(0, 1 - f, f))
        ]:
            ax.plot(
                [pairs[0][0], pairs[1][0]], [pairs[0][1], pairs[1][1]],
                color="#E0E0E0", lw=0.8, zorder=1
            )

    ax.text(v_top[0], v_top[1] + 0.12, "EZ", ha="center", fontsize=22, fontweight="bold")
    ax.text(v_left[0] - 0.08, v_left[1] - 0.10, "PZ", ha="right", fontsize=22, fontweight="bold")
    ax.text(v_right[0] + 0.08, v_right[1] - 0.10, "NIZ", ha="left", fontsize=22, fontweight="bold")

    ax.set_title(stage_name, fontsize=24, pad=30)

    if sub_df is not None and not sub_df.empty:
        x, y = _tri_to_xy(sub_df["p_EZ"].values, sub_df["p_PZ"].values, sub_df["p_NIZ"].values)
        for zone in ZONES:
            mask = (sub_df["dominant_zone"] == zone).values
            if mask.any():
                ax.scatter(
                    x[mask], y[mask], s=40, facecolor=COLORS[zone],
                    edgecolor="white", lw=0.8, alpha=0.9, rasterized=True, zorder=2
                )

    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(-0.35, SQRT3 / 2 + 0.35)
    ax.set_aspect("equal")
    ax.axis("off")

# 5. Generate composite figure
def make_composite_figure():
    # Fix math rendering: wrap inline formulas with $
    conditions = [
        ("Gamma", "01", r"Gamma | \(\mathbf{L}^\times_{(0,1)}\)"),
        ("Gamma", "12", r"Gamma | \(\mathbf{L}^\times_{(1,2)}\)"),
        ("HFO", "01", r"HFO | \(\mathbf{L}^\times_{(0,1)}\)"),
        ("HFO", "12", r"HFO | \(\mathbf{L}^\times_{(1,2)}\)")
    ]

    fig = plt.figure(figsize=(22, 18))

    gs_main = gridspec.GridSpec(
        2, 1, height_ratios=[1.0, 1.1], hspace=0.25,
        left=0.08, right=0.98, top=0.95, bottom=0.06
    )

    # Panel A
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs_main[0], wspace=0.15, hspace=0.45)
    for idx, (band, lap, title) in enumerate(conditions):
        row, col = idx // 2, idx % 2
        ax = fig.add_subplot(gs_a[row, col])
        df_a = load_data_a(band, lap)
        draw_box_panel(ax, df_a, title)

    fig.text(
        0.01, 0.73, r"\(\Delta\) Zone affiliation entropy",
        va='center', rotation=90, fontsize=24
    )
    fig.text(0.01, 0.96, "a", fontsize=38, fontweight="bold", va="bottom", ha="left")

    # Panel B
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs_main[1], wspace=0.15, hspace=0.3)
    for idx, (band, lap, title) in enumerate(conditions):
        row, col = idx // 2, idx % 2

        gs_b_inner = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_b[row, col], wspace=0.0)
        df_b = load_data_b(band, lap)

        for s_idx, stage in enumerate(STAGES):
            ax_tri = fig.add_subplot(gs_b_inner[0, s_idx])
            sub_df = df_b[df_b["stage"] == stage] if df_b is not None else None
            draw_ternary_single(ax_tri, sub_df, stage)

            # Left vertical label
            if s_idx == 0:
                ax_tri.text(
                    -0.18, 0.5, title, transform=ax_tri.transAxes,
                    fontsize=22, rotation=90, va="center", ha="right"
                )

    fig.text(0.01, 0.47, "b", fontsize=38, fontweight="bold", va="bottom", ha="left")

    # Unified legend
    handles_all = [
        plt.Line2D(
            [0], [0], marker='s', color='w', markerfacecolor=COLORS[z],
            markeredgecolor='white', markersize=16, label=z
        ) for z in ZONES
    ]

    fig.legend(
        handles=handles_all, frameon=False, loc="lower center", ncol=3,
        bbox_to_anchor=(0.5, 0.01), fontsize=24, handletextpad=0.5, columnspacing=3.0
    )

    # Save
    out_png = os.path.join(OUT_DIR, "Fig6_Multi_Condition_Composite.png")
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {out_png}")

# 6. Execution
if __name__ == "__main__":
    make_composite_figure()