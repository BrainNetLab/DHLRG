import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from core.construct_simplicial_complexes import *
from core.utils import *
from core.renormalize import *
from core import scomplex

data_dir   = "../data/SEEG/processed_data/ictal_multichannel"
save_dir   = "../figures/tau_selection_all"
excel_path = "../data/SEEG/Patient_Information_Table.xlsx"
os.makedirs(save_dir, exist_ok=True)

bands = ["Gamma", "HFO"]
band_window = {
    "Gamma": {"win_L": 1.0, "step": 0.5},
    "HFO":   {"win_L": 0.5, "step": 0.25},
}

I = 20
SPARSITY = 0.6
exm, exM, ntau = -3, 3, 100
laplacians_types = ["01", "12"]
TAU_GRID = np.logspace(-3, 3, 100)
RANDOM_SEED = 42

COLOR_C_01 = "#fea600"
COLOR_C_12 = "#a20655"
COLOR_N    = "#02405c"

def get_stages(total_sec, Pre, Episode, End):
    pre_start_sec   = 0.0
    pre_end_sec     = max(0, Episode - Pre)
    ictal_start_sec = pre_end_sec
    ictal_end_sec   = max(0, End - Pre)
    post_start_sec  = ictal_end_sec
    post_end_sec    = total_sec

    pre_end_sec   = min(pre_end_sec,   total_sec)
    ictal_end_sec = min(ictal_end_sec, total_sec)

    return {
        "Pre":   (pre_start_sec,   pre_end_sec),
        "Ictal": (ictal_start_sec,  ictal_end_sec),
        "Post":  (post_start_sec,   post_end_sec),
    }

def compute_curves_for_one_lap(sc, lap, tau_grid, exm, exM, ntau):
    k, l = int(lap[0]), int(lap[1])
    L = scomplex.XO_laplacian(sc, k=k, l=l)
    D, U = np.linalg.eigh(L)
    D = np.abs(D)
    C, tau_space, _ = compute_entropic_C(D, exm, exM, ntau)

    Ns = np.array([
        renormalize_single_step(
            sc, tau, k, l, D=D, U=U, VERBOSE=False
        )[0]["n0"]
        for tau in tau_grid
    ])

    log_tau = np.log10(tau_grid)
    dN = np.gradient(Ns.astype(float), log_tau)
    i_min = int(np.argmin(dN))
    tau_star = tau_grid[i_min]

    return {
        "lap": lap,
        "C": C,
        "tau_space": tau_space,
        "Ns": Ns,
        "tau_grid": tau_grid,
        "tau_star": tau_star,
    }

def plot_two_panels(sc, results, savepath):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    color_map = {"01": COLOR_C_01, "12": COLOR_C_12}

    for ax, res in zip(axes, results):
        lap       = res["lap"]
        C         = res["C"]
        tau_space = res["tau_space"]
        Ns        = res["Ns"]
        tau_grid  = res["tau_grid"]
        tau_star  = res["tau_star"]
        c = color_map[lap]

        ax.loglog(tau_space, C, color=c, lw=1.5, zorder=3)
        ax.set_xlabel(r"$\tau$", fontsize=18)
        ax.set_ylabel(r"$C$", color=c, fontsize=18)
        ax.tick_params(axis="y", labelcolor=c, labelsize=16, width=1, length=5)
        ax.tick_params(axis="x", labelsize=16, width=1, length=5)
        ax.set_xlim([10**-3, 10**3])
        ax.set_ylim([1e-2, 1e1])

        ax2 = ax.twinx()
        ax2.semilogx(tau_grid, Ns, color=COLOR_N, lw=1.5, ls="-", zorder=1)
        ax2.set_ylabel("Number of nodes", color=COLOR_N, fontsize=18)
        ax2.tick_params(axis="y", labelcolor=COLOR_N, labelsize=16, width=1, length=5)
        ymin, ymax, yticks = nice_axis_limits(Ns, max_ticks=5)
        ax2.set_ylim([ymin, ymax])
        ax2.set_yticks(yticks)

        ax.axvline(tau_star, color=c, ls=":", lw=1.5, alpha=0.9, zorder=10)
        i_c = int(np.argmin(np.abs(tau_space - tau_star)))
        ax.scatter([tau_star], [C[i_c]], color=c, s=50, edgecolors="k", linewidths=0.8, zorder=10)

        ax.annotate(
            r"$\tau^*$",
            xy=(tau_star, C[i_c]),
            xytext=(8, 10), textcoords="offset points",
            color="black", fontsize=14, fontweight="bold",
            ha="left", va="bottom",
        )
        ax.annotate(
            f"= {tau_star:.2f}",
            xy=(tau_star, C[i_c]),
            xytext=(26, 10), textcoords="offset points",
            color="black", fontsize=14, fontweight="normal",
            ha="left", va="bottom",
        )

        ax.set_title(rf"$\mathbf{{L}}_{{( {lap[0]},{lap[1]} )}}$", fontsize=16)
        sns.despine(ax=ax, right=False, top=True)

    fig.tight_layout()
    fig.savefig(savepath, dpi=300, bbox_inches="tight")
    plt.close(fig)

def process_one(fpath, pid, sz, band, Pre, Episode, End, fs, rng,
                summary_rows):
    """Returns True if at least one figure was generated."""
    if not os.path.exists(fpath):
        print(f"  [skip] missing {fpath}")
        return False

    data = load_data_mat(fpath)
    N, T_total = data.shape
    total_sec = T_total / fs
    print(f"  total_sec = {total_sec:.1f}")

    stages = get_stages(total_sec, Pre, Episode, End)
    for name, (t1, t2) in stages.items():
        print(f"    {name}: {t1:.1f} - {t2:.1f} s")

    win_L = band_window[band]["win_L"]
    step  = band_window[band]["step"]

    produced = False
    for stage_name, (t1, t2) in stages.items():
        if t2 <= t1:
            print(f"    [{stage_name}] empty stage, skip")
            continue

        idx1 = int(t1 * fs)
        idx2 = int(t2 * fs)
        if idx1 >= T_total or idx2 <= idx1:
            print(f"    [{stage_name}] invalid indices, skip")
            continue

        data_stage = data[:, idx1:idx2]
        windows = sliding_windows(data_stage, fs, win_L, step)
        if len(windows) == 0:
            print(f"    [{stage_name}] no windows, skip")
            continue

        win_idx = int(rng.integers(0, len(windows)))
        X = windows[win_idx]
        print(f"    [{stage_name}] {len(windows)} windows, picked idx={win_idx}")

        try:
            simplicial = simplicial_complex_mvts(X, I, SPARSITY)
            simplices  = simplicial.create_simplicial_complex()
            sc = convert_to_scomplex_format(simplices, max_dim=2)
        except Exception as e:
            print(f"    [{stage_name}] construction failed: {e}")
            continue

        print(f"    n0={sc['n0']}, n1={sc['n1']}, n2={sc['n2']}")

        try:
            results = [
                compute_curves_for_one_lap(sc, lap, TAU_GRID, exm, exM, ntau)
                for lap in laplacians_types
            ]
        except Exception as e:
            print(f"    [{stage_name}] curve computation failed: {e}")
            continue

        fname = os.path.join(
            save_dir,
            f"P{pid:03d}_SZ{sz:02d}_{band}_{stage_name}_C_N_tau.png"
        )
        plot_two_panels(sc, results, fname)
        produced = True

        for r in results:
            summary_rows.append({
                "patient":   pid,
                "seizure":   sz,
                "band":      band,
                "stage":     stage_name,
                "laplacian": r["lap"],
                "tau_star":  r["tau_star"],
                "n0": sc["n0"], "n1": sc["n1"], "n2": sc["n2"],
            })
    return produced

def main():
    # ---- read patient info ----
    df = pd.read_excel(excel_path, sheet_name="ictal")
    df["Pxxx"]   = df["Pxxx"].ffill()
    df["patient"] = df["Pxxx"].str.extract(r"P(\d+)").astype(pd.Int64Dtype())
    df["seizure"] = df["SZxx"].str.extract(r"SZ(\d+)").astype(pd.Int64Dtype())
    df = df.dropna(subset=["patient", "seizure"])
    df["patient"] = df["patient"].astype(int)
    df["seizure"] = df["seizure"].astype(int)
    df = df[["patient", "seizure", "Pre", "Episode", "End", "fs"]]
    df = df.sort_values(["patient", "seizure"])
    df = df.groupby("patient").head(2).reset_index(drop=True)

    print(f"Total patient-seizure pairs: {len(df)}")
    print(df.to_string(index=False))

    rng = np.random.default_rng(RANDOM_SEED)
    summary_rows = []

    for _, row in df.iterrows():
        pid = int(row["patient"])
        sz  = int(row["seizure"])
        fs  = int(row["fs"])
        Pre     = int(row["Pre"])
        Episode = int(row["Episode"])
        End     = int(row["End"])

        print(f"\n=== P{pid:03d} SZ{sz:02d} (fs={fs}) ===")

        for band in bands:
            if band == "HFO" and fs < 1000:
                print(f"  [{band}] skipped (fs < 1000)")
                continue

            fpath = os.path.join(data_dir,
                                 f"P{pid:03d}_SZ{sz:02d}_{band}.mat")
            print(f"  [{band}] {os.path.basename(fpath)}")
            process_one(fpath, pid, sz, band,
                        Pre, Episode, End, fs, rng, summary_rows)

    df_sum = pd.DataFrame(summary_rows)
    if len(df_sum) > 0:
        out_csv = os.path.join(save_dir, "tau_star_summary_all.csv")
        df_sum.to_csv(out_csv, index=False)
        print(f"\nSaved summary: {out_csv}  ({len(df_sum)} rows)")
        print(df_sum.head(10).to_string(index=False))
    else:
        print("\nNo results produced.")

if __name__ == "__main__":
    main()