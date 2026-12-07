"""
Generates synthetic time series from higher-order Kuramoto dynamics.
"""
import os
import itertools
import numpy as np
from datetime import datetime
from core.scomplex import pseudofractal_d2, NGF

def generate_random_complex(N, p2=0.1, p3=0.01, seed=None):
    """Generate random simplicial complex with controlled edge and triangle probabilities."""
    if seed is not None:
        np.random.seed(seed)

    edges = set()
    triangles = set()

    # Generate edges with probability p2
    for i, j in itertools.combinations(range(N), 2):
        if np.random.rand() < p2:
            edges.add((i, j) if i < j else (j, i))

    # Generate triangles with probability p3
    for comb in itertools.combinations(range(N), 3):
        if np.random.rand() < p3:
            t = tuple(sorted(comb))
            triangles.add(t)
            edges.update([(t[0], t[1]), (t[0], t[2]), (t[1], t[2])])

    # Ensure all N nodes appear in at least one edge
    connected_nodes = set()
    for e in edges:
        connected_nodes.add(e[0])
        connected_nodes.add(e[1])

    for node in range(N):
        if node not in connected_nodes:
            other = np.random.randint(0, N)
            while other == node:
                other = np.random.randint(0, N)
            edges.add((node, other) if node < other else (other, node))

    return list(edges), list(triangles)

def generate_pseudofractal_complex(target_N=50):
    """Generate a 2-dimensional pseudofractal simplicial complex."""
    steps = 3  # Fixed lmax = 4
    sc = pseudofractal_d2(steps)
    actual_N = sc['n0']
    print(f"  Pseudofractal: steps={steps}, actual N={actual_N} (target={target_N})")

    edges = [tuple(e) for e in sc['edges']]
    faces = [tuple(f) for f in sc['faces']]
    return edges, faces

def generate_ngf_complex(N=50, d=2, s=1, beta=5.0, M=1, seed=None):
    """Generate a Network Geometry with Flavour (d=2) simplicial complex."""
    if seed is not None:
        np.random.seed(seed)

    sc = NGF(d, N, s, beta, M)
    edges = [tuple(e) for e in sc['edges']]
    faces = [tuple(f) for f in sc['faces']]
    return edges, faces

def remap_nodes(edges, triangles):
    """Remap node indices to be continuous from 0 to N-1."""
    all_nodes = set()
    for e in edges:
        all_nodes.add(e[0])
        all_nodes.add(e[1])
    for t in triangles:
        all_nodes.add(t[0])
        all_nodes.add(t[1])
        all_nodes.add(t[2])

    node_list = sorted(list(all_nodes))
    node_to_idx = {node: idx for idx, node in enumerate(node_list)}
    N = len(node_list)

    remapped_edges = [(node_to_idx[e[0]], node_to_idx[e[1]]) for e in edges]
    remapped_triangles = [(node_to_idx[t[0]], node_to_idx[t[1]], node_to_idx[t[2]]) for t in triangles]

    return remapped_edges, remapped_triangles, node_to_idx, N

class HighorderKuramoto:
    """
    Kuramoto model with pairwise and triadic interactions:
    theta_dot_i = omega_i + sum_j a^(2)_ij sin(theta_j - theta_i) + sum_{j,k} a^(3)_ijk sin(theta_j + theta_k - 2*theta_i)
    """
    def __init__(self, N, edges, triangles, dt=0.01, seed=None):
        self.N = N
        self.edges = edges
        self.triangles = triangles
        self.dt = dt

        for e in edges:
            if e[0] >= N or e[1] >= N:
                raise ValueError(f"Edge {e} contains index >= N={N}")
        for t in triangles:
            if t[0] >= N or t[1] >= N or t[2] >= N:
                raise ValueError(f"Triangle {t} contains index >= N={N}")

        rng = np.random.RandomState(seed)
        self.theta = 2 * np.pi * rng.rand(N)
        self.omega = rng.randn(N) * 0.3

    def set_coupling_functions(self, K2_func, K3_func):
        """Set time-dependent coupling functions."""
        self.K2_func = K2_func
        self.K3_func = K3_func

    def step(self, t):
        """Perform one integration step."""
        K2 = self.K2_func(t)
        K3 = self.K3_func(t)
        dtheta = self.omega.copy()

        # Pairwise interactions
        if K2 != 0.0:
            for i, j in self.edges:
                delta = self.theta[j] - self.theta[i]
                dtheta[i] += K2 * np.sin(delta)
                dtheta[j] -= K2 * np.sin(delta)

        # Triadic interactions
        if K3 != 0.0 and self.triangles:
            for i, j, k in self.triangles:
                dtheta[i] += K3 * np.sin(self.theta[j] + self.theta[k] - 2.0 * self.theta[i])
                dtheta[j] += K3 * np.sin(self.theta[i] + self.theta[k] - 2.0 * self.theta[j])
                dtheta[k] += K3 * np.sin(self.theta[i] + self.theta[j] - 2.0 * self.theta[k])

        self.theta = (self.theta + self.dt * dtheta) % (2 * np.pi)

    def run(self, total_steps, transient=5000, record_K=True):
        """Run the simulation."""
        # Discard transient dynamics
        for t in range(transient):
            self.step(t)

        data = np.zeros((self.N, total_steps), dtype=np.float32)
        K2_hist = None
        K3_hist = None

        if record_K:
            K2_hist = np.zeros(total_steps, dtype=np.float32)
            K3_hist = np.zeros(total_steps, dtype=np.float32)

        # Main simulation loop
        for t in range(total_steps):
            actual_t = transient + t
            self.step(actual_t)
            data[:, t] = self.theta
            if record_K:
                K2_hist[t] = self.K2_func(actual_t)
                K3_hist[t] = self.K3_func(actual_t)

        if record_K:
            return data, (K2_hist, K3_hist)
        return data

def generate_simulated_dataset():
    """Main function to generate the synthetic dataset."""

    # Simulation parameters
    T = 20000
    TRANSIENT = 10000
    DT = 0.01
    N_TARGET = 50
    SEEDS = [0, 1, 2, 3, 4]

    # State segmentation
    N_STATES = 5
    state_params = [
        {'K2': 0.2, 'K3': 0.1},
        {'K2': 0.4, 'K3': 0.3},
        {'K2': 0.7, 'K3': 0.5},
        {'K2': 1.0, 'K3': 0.7},
        {'K2': 1.4, 'K3': 0.9},
    ]
    if N_STATES != len(state_params):
        raise ValueError("Length of N_STATES and state_params must match.")
    state_duration = T // N_STATES

    # Time window configuration
    WINDOW_SIZE = 1000
    WINDOWS_PER_STATE = 10

    window_centers = []
    window_labels = []
    for s in range(N_STATES):
        lo = s * state_duration + WINDOW_SIZE // 2
        hi = (s + 1) * state_duration - WINDOW_SIZE // 2
        if hi <= lo:
            raise ValueError(f"Window range for state {s} is empty. Increase state_duration or decrease WINDOW_SIZE.")
        centers_s = np.linspace(lo, hi, WINDOWS_PER_STATE).astype(int)
        window_centers.extend(centers_s.tolist())
        window_labels.extend([f'state{s}'] * WINDOWS_PER_STATE)

    window_centers = np.array(window_centers)
    window_labels = np.array(window_labels)
    num_windows = len(window_centers)

    print("Window configuration:")
    print(f"  Window size: {WINDOW_SIZE}, windows per state: {WINDOWS_PER_STATE}")
    print(f"  Total windows: {num_windows}")
    for i in range(N_STATES):
        print(f"  State {i} windows: {np.sum(window_labels == f'state{i}')}")
    print()

    # Coupling functions (piecewise constant)
    def make_K_funcs(state_params, transient, state_duration, n_states):
        def get_state_idx(t):
            t_rec = t - transient
            if t_rec < 0:
                return 0
            idx = int(t_rec // state_duration)
            return min(idx, n_states - 1)

        def K2_func(t):
            return state_params[get_state_idx(t)]['K2']

        def K3_func(t):
            return state_params[get_state_idx(t)]['K3']

        return K2_func, K3_func

    K2_func, K3_func = make_K_funcs(state_params, TRANSIENT, state_duration, N_STATES)

    # Topology generators
    topologies = {
        'random': lambda s: generate_random_complex(N_TARGET, p2=0.1, p3=0.01, seed=s),
        'pseudofractal': lambda s: generate_pseudofractal_complex(N_TARGET),
        'ngf_s1': lambda s: generate_ngf_complex(N_TARGET, d=2, s=1, beta=5.0, seed=s),
    }

    out_dir = "./dataset"
    os.makedirs(out_dir, exist_ok=True)

    # Pre-check topology sizes
    print("Topology size check:")
    for topo_name, topo_gen in topologies.items():
        test_edges, test_triangles = topo_gen(0)
        _, _, _, test_N = remap_nodes(test_edges, test_triangles)
        print(f"  {topo_name:15s}: N={test_N:3d}, edges={len(test_edges):4d}, triangles={len(test_triangles):4d}")
    print()

    # Generate datasets
    total_simulations = len(topologies) * len(SEEDS)
    sim_count = 0

    for topo_name, topo_gen in topologies.items():
        for seed in SEEDS:
            edges, triangles = topo_gen(seed * 10)
            remapped_edges, remapped_triangles, node_mapping, N = remap_nodes(edges, triangles)

            print(f"[{datetime.now().strftime('%H:%M:%S')}] Topology: {topo_name:15s} | N={N:3d} | Seed={seed}")

            sim_count += 1
            sim = HighorderKuramoto(N, remapped_edges, remapped_triangles, dt=DT, seed=seed * 100)
            sim.set_coupling_functions(K2_func, K3_func)

            print(f"    [{sim_count}/{total_simulations}] running ...", end='', flush=True)
            data, (K2_hist, K3_hist) = sim.run(T, transient=TRANSIENT, record_K=True)
            print(" done")

            fname = f"{out_dir}/kuramoto_{topo_name}_N{N}_states{N_STATES}_seed{seed}.npz"
            np.savez_compressed(
                fname,
                data=data,
                edges=np.array(remapped_edges, dtype=int),
                triangles=np.array(remapped_triangles, dtype=int),
                K2_hist=K2_hist,
                K3_hist=K3_hist,
                window_size=WINDOW_SIZE,
                windows_per_state=WINDOWS_PER_STATE,
                num_windows=num_windows,
                window_centers=window_centers,
                window_labels=window_labels,
                N_STATES=N_STATES,
                state_params=np.array([(p['K2'], p['K3']) for p in state_params]),
                state_duration=state_duration,
                model='kuramoto',
                topology=topo_name,
                N=N,
                T=T,
                dt=DT,
                seed=seed,
            )

    print(
        f"\n[{datetime.now().strftime('%H:%M:%S')}] All synthetic data generation completed. Total simulations: {total_simulations}")

if __name__ == '__main__':
    generate_simulated_dataset()