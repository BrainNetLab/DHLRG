import os
import matplotlib.pyplot as plt
import seaborn as sns
from core.construct_simplicial_complexes import *
from core.utils import *
from core.renormalize import *
from core import scomplex

# 1. Configuration
data_dir = "../data/SEEG/processed_data/ictal_multichannel"
save_dir = "../figures/C_renormalization"
os.makedirs(save_dir, exist_ok=True)

patient_id = "P008"
seizure_id = "SZ01"
Pre, Episode, End = 1687, 1694, 2220
fs = 1024
date_tag = f"{patient_id}_{seizure_id}"

bands = ["Gamma", "HFO"]
band_window = {
    "Gamma": {"win_L": 1.0, "step": 0.5},
    "HFO": {"win_L": 0.5, "step": 0.25},
}

I = 20
SPARSITY = 0.6
exm, exM, ntau = -3, 3, 100
laplacians_types = ["01", "12"]
TAU_GRID = np.logspace(-3, 3, 100)
RANDOM_SEED = 42
N_STEPS = 3  # Number of renormalization steps (excluding step 0)
STEP_COLORS = ["#02405c", "#fea600", "#a20655", "#4b3596", "#5e96c5"]

# Set matplotlib style for math rendering
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "axes.unicode_minus": False,
})

# 2. Stage division
def get_stages(total_sec, Pre, Episode, End):
    pre_start_sec = 0.0
    pre_end_sec = max(0, Episode - Pre)
    ictal_start_sec = pre_end_sec
    ictal_end_sec = max(0, End - Pre)
    post_start_sec = ictal_end_sec
    post_end_sec = total_sec
    pre_end_sec = min(pre_end_sec, total_sec)
    ictal_end_sec = min(ictal_end_sec, total_sec)
    return {
        "Pre": (pre_start_sec, pre_end_sec),
        "Ictal": (ictal_start_sec, ictal_end_sec),
        "Post": (post_start_sec, post_end_sec),
    }

# 3. Renormalization series for a single Laplacian
def compute_renorm_series(sc, lap, tau_grid, exm, exM, ntau, n_steps=3):
    """
    Compute renormalization for a given Laplacian over 0..n_steps.
    For each step:
      1) Compute C(tau) using the current complex (definition matches original C)
      2) Use current Ns(tau) curve, take argmin dN/dlog(tau) to get tau*
      3) Apply one renormalization step with tau* to get the next level
    Returns: list of dict, length = n_steps + 1
    """
    k, l = int(lap[0]), int(lap[1])
    results = []
    sc_cur = sc

    for step in range(n_steps + 1):
        # Spectral decomposition of the current complex
        L = scomplex.XO_laplacian(sc_cur, k=k, l=l)
        D, U = np.linalg.eigh(L)
        D_abs = np.abs(D)

        # Compute C(tau)
        C, tau_space, _ = compute_entropic_C(D_abs, exm, exM, ntau)

        # Compute Ns(tau): number of vertices remaining after one renormalization step at tau
        Ns = np.full(len(tau_grid), np.nan, dtype=float)
        for it, tau in enumerate(tau_grid):
            try:
                new_sc = renormalize_single_step(sc_cur, tau, k, l, D=D, U=U, VERBOSE=False)[0]
                Ns[it] = new_sc["n0"]
            except Exception:
                Ns[it] = np.nan

        # tau* = argmin dN/dlog(tau)
        log_tau = np.log10(tau_grid)
        dN = np.gradient(Ns, log_tau)
        if np.all(np.isnan(dN)):
            tau_star = float(tau_grid[len(tau_grid) // 2])
        else:
            i_min = int(np.nanargmin(dN))
            tau_star = float(tau_grid[i_min])

        # Compute SIP
        C_safe = np.maximum(np.abs(C), 1e-30)
        try:
            ymax_step = 1 if step == 0 else 0.5  # Narrow scan upper bound after peak drops
            sip = float(measure_SI(tau_space, C_safe,
                                   epsilon=0.1, ymin=-5, ymax=ymax_step, ny=70))
        except Exception:
            sip = np.nan

        results.append({
            "step": step,
            "C": C,
            "tau_space": tau_space,
            "Ns": Ns,
            "tau_star": tau_star,
            "n0": int(sc_cur["n0"]),
            "n1": int(sc_cur["n1"]),
            "n2": int(sc_cur["n2"]),
            "sip": sip,
        })

        # Apply one renormalization step with tau*
        if step < n_steps:
            try:
                sc_next = renormalize_single_step(sc_cur, tau_star, k, l, D=D, U=U, VERBOSE=False)[0]
            except Exception as e:
                print(f"    [warn] lap {lap} step {step + 1} renorm failed: {e}")
                sc_next = sc_cur

            if sc_next["n0"] <= 1:
                # Degenerated, pad the rest with placeholders
                for extra in range(step + 1, n_steps + 1):
                    fake = dict(results[-1])
                    fake["step"] = extra
                    fake["sip"] = np.nan
                    fake["tau_star"] = np.nan
                    results.append(fake)
                break
            sc_cur = sc_next
    return results

# 4. Plotting
def plot_renorm_series(all_results, savepath):
    laps = list(all_results.keys())
    n_laps = len(laps)
    fig, axes = plt.subplots(1, n_laps, figsize=(7 * n_laps, 5), squeeze=False)
    axes = axes[0]

    for ax, lap in zip(axes, laps):
        results = all_results[lap]

        for r in results:
            step = r["step"]
            color = STEP_COLORS[step % len(STEP_COLORS)]

            if step == 0:
                label = rf"Starting complex  (\(n_0 = {r['n0']}\))"
            else:
                if np.isfinite(r["tau_star"]):
                    label = (rf"Step {step}  "
                             rf"(\(\tau^* = {r['tau_star']:.2f}\),  "
                             rf"\(n_0' = {r['n0']}\))")
                else:
                    label = rf"Step {step}  (\(n_0' = {r['n0']}\))"

            ax.loglog(
                r["tau_space"], r["C"],
                color=color, lw=1.8, alpha=1.0,
                label=label, zorder=3 + step,
            )

        ax.set_xlabel(r"\(\tau\)", fontsize=18)
        ax.set_ylabel(r"\(C\)", fontsize=18)
        ax.tick_params(axis="y", labelsize=16, width=1, length=5)
        ax.tick_params(axis="x", labelsize=16, width=1, length=5)
        ax.set_xlim([1e-3, 1e2])
        ax.set_ylim([1e-2, 1e1 + 50])
        ax.set_title(
            rf"\(\mathbf{{L}}^\times_{{( {lap[0]},{lap[1]} )}}\)",
            fontsize=18, pad=15,
        )

        # Legend in upper left, ordered by step
        ax.legend(
            fontsize=10,
            loc="upper left",
            frameon=False,
        )
        sns.despine(ax=ax, top=True)

    fig.tight_layout()
    fig.savefig(savepath, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {savepath}")

# 5. Main
def main():
    rng = np.random.default_rng(RANDOM_SEED)

    for band in bands:
        fpath = os.path.join(data_dir, f"{patient_id}_{seizure_id}_{band}.mat")
        if not os.path.exists(fpath):
            print(f"[skip] {fpath} not found")
            continue

        data = load_data_mat(fpath)
        N, T_total = data.shape
        total_sec = T_total / fs
        print(f"\n=== {band} | total_sec={total_sec:.1f} ===")

        stages = get_stages(total_sec, Pre, Episode, End)
        for name, (t1, t2) in stages.items():
            print(f"  {name}: {t1:.1f} - {t2:.1f} s")

        win_L = band_window[band]["win_L"]
        step = band_window[band]["step"]

        for stage_name, (t1, t2) in stages.items():
            if t2 <= t1:
                print(f"  [{band} {stage_name}] empty stage, skip")
                continue

            idx1 = int(t1 * fs)
            idx2 = int(t2 * fs)
            if idx1 >= T_total or idx2 <= idx1:
                print(f"  [{band} {stage_name}] invalid indices, skip")
                continue

            data_stage = data[:, idx1:idx2]
            windows = sliding_windows(data_stage, fs, win_L, step)
            if len(windows) == 0:
                print(f"  [{band} {stage_name}] no windows, skip")
                continue

            win_idx = int(rng.integers(0, len(windows)))
            X = windows[win_idx]
            print(f"  [{band} {stage_name}] "
                  f"{len(windows)} windows, picked idx={win_idx}")

            simplicial = simplicial_complex_mvts(X, I, SPARSITY)
            simplices = simplicial.create_simplicial_complex()
            sc = convert_to_scomplex_format(simplices, max_dim=2)
            print(f"    n0={sc['n0']}, n1={sc['n1']}, n2={sc['n2']}")

            # Renormalization series for each Laplacian
            all_results = {}
            for lap in laplacians_types:
                res = compute_renorm_series(sc, lap, TAU_GRID, exm, exM, ntau, n_steps=N_STEPS)
                all_results[lap] = res
                for r in res:
                    print(f"    lap {lap} step {r['step']}: "
                          f"n0={r['n0']:>3d}, "
                          f"tau*={r['tau_star']:.4f}, "
                          f"SIP={r['sip']:.3f}")

            # Plot
            fname = os.path.join(save_dir, f"{date_tag}_{band}_{stage_name}_C_renorm.png")
            plot_renorm_series(all_results, fname)

            # Save SIP table
            sip_fname = os.path.join(save_dir, f"{date_tag}_{band}_{stage_name}_SIP.txt")
            with open(sip_fname, "w", encoding="utf-8") as f:
                f.write("lap\tstep\tn0\tn1\tn2\ttau_star\tSIP\n")
                for lap in laplacians_types:
                    for r in all_results[lap]:
                        f.write(
                            f"{lap}\t{r['step']}\t{r['n0']}\t{r['n1']}\t"
                            f"{r['n2']}\t{r['tau_star']:.6f}\t{r['sip']:.6f}\n"
                        )
            print(f"saved SIP: {sip_fname}")

if __name__ == "__main__":
    main()