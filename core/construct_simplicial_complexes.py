import itertools
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from core.SPDPE import SPDPE

class simplicial_complex_mvts():
    def __init__(self, multivariate_time_series, I, spar, n_jobs=1):
        self.raw_data = np.asarray(multivariate_time_series, dtype=float)
        nR, T = np.shape(self.raw_data)
        self.I = I
        self.sparsity = spar
        self.num_ROI = nR
        self.n_jobs = max(1, int(n_jobs))
        # Edges
        self.ets_indexes = {}
        self.ets_max = 0.0
        self.ets_min = 0.0
        # Triplets
        self.triplets_indexes = {}
        self.triplets_max = 0.0
        self.triplets_min = 0.0
        self.edge_weights = {}
        self.triplet_weights = {}
        # Variables for the filtration
        self.list_simplices = []
        self.list_violations = []
        # Compute edge and triplet weights during initialization
        self.compute_topological_shape()

    def _spdpe_for_index(self, index):
        """Compute the SPDPE weight for a subset of nodes. index is a tuple/list/array of node indices."""
        data = self.raw_data[list(index), :].T
        return SPDPE(data, I=self.I)

    def _compute_weights_parallel(self, indices):
        """Compute weights for multiple node subsets, optionally using thread-based parallelism."""
        indices = list(indices)
        if len(indices) == 0:
            return []
        if self.n_jobs <= 1 or len(indices) == 1:
            return [self._spdpe_for_index(idx) for idx in indices]
        with ThreadPoolExecutor(max_workers=self.n_jobs) as ex:
            return list(ex.map(self._spdpe_for_index, indices))

    def compute_topological_shape(self):
        # Edges
        u, v = np.triu_indices(self.num_ROI, k=1, m=self.num_ROI)
        edge_indices = [(int(i), int(j)) for i, j in zip(u, v)]
        edge_w_list = self._compute_weights_parallel(edge_indices)
        self.edge_weights = {}
        for idx, w in zip(edge_indices, edge_w_list):
            self.edge_weights[idx] = float(w)
        if edge_w_list:
            self.ets_min = float(np.min(edge_w_list))
            self.ets_max = float(np.max(edge_w_list))
        else:
            self.ets_min = 0.0
            self.ets_max = 0.0
        self.ets_indexes = {k: idx for k, idx in enumerate(edge_indices)}
        # Triplets
        triplet_indices = list(itertools.combinations(range(self.num_ROI), 3))
        triplet_w_list = self._compute_weights_parallel(triplet_indices)
        self.triplet_weights = {}
        for idx, w in zip(triplet_indices, triplet_w_list):
            self.triplet_weights[idx] = float(w)
        if triplet_w_list:
            self.triplets_min = float(np.min(triplet_w_list))
            self.triplets_max = float(np.max(triplet_w_list))
        else:
            self.triplets_min = 0.0
            self.triplets_max = 0.0
        self.triplets_indexes = {k: idx for k, idx in enumerate(triplet_indices)}
        self.idx_list_triplets = triplet_indices

    def find_max_weight(self):
        return float(max(self.ets_max, self.triplets_max))

    def Sparsity_function(self, data, sparsity=0.7):
        """Keep simplices with weight >= quantile(sparsity)."""
        if not data:
            return []
        weights = np.asarray([w for _, w in data], dtype=float)
        if weights.size == 0:
            return []
        value = np.quantile(weights, q=sparsity)
        return [(s, w) for s, w in data if w >= value]

    def fix_violations(self, list_simplices):
        """Remove triplets that violate the filtration condition so that all sub-simplices exist."""
        list_simplices_for_filtration = []
        list_edges_for_permutations = []
        list_triplets_for_permutations = []
        for simplices, weight in list_simplices:
            simplices = tuple(int(x) for x in simplices)
            if len(simplices) == 1:
                list_simplices_for_filtration.append((simplices, weight))
            elif len(simplices) == 2:
                list_edges_for_permutations.append((simplices, weight))
            elif len(simplices) == 3:
                list_triplets_for_permutations.append((simplices, weight))
        list_edges_permutations = self.Sparsity_function(
            list_edges_for_permutations, sparsity=self.sparsity
        )
        list_triplets_permutations = self.Sparsity_function(
            list_triplets_for_permutations, sparsity=self.sparsity
        )
        set_edges = set()
        for simplices, weight in list_edges_permutations:
            list_simplices_for_filtration.append((simplices, weight))
            set_edges.add(simplices)
        # A triplet is kept only if all three of its sub-edges are in the sparse edge set
        for simplices, weight in list_triplets_permutations:
            if all(t in set_edges for t in itertools.combinations(simplices, 2)):
                list_simplices_for_filtration.append((simplices, weight))
        return list_simplices_for_filtration

    def create_simplicial_complex(self):
        list_simplices = []
        # Node weights must be smaller than all edge/triplet weights so nodes enter the filtration first
        m_weight = min(self.ets_min, self.triplets_min) - 1e-12
        for i in range(self.num_ROI):
            list_simplices.append(((i,), m_weight))
        # Edges
        for idx, w in self.edge_weights.items():
            list_simplices.append((idx, w))
        # Triplets
        for idx, w in self.triplet_weights.items():
            list_simplices.append((idx, w))
        return self.fix_violations(list_simplices)

    def to_scomplex_format(self, max_dim=2):
        """Build the simplicial complex and convert it to an scomplex-style dictionary."""
        list_simplices = self.create_simplicial_complex()
        return convert_to_scomplex_format(list_simplices, max_dim=max_dim)

def convert_to_scomplex_format(list_simplices, max_dim=2):
    """Convert the internal simplicial complex list to a dictionary format compatible with common TDA packages."""
    keys = ["nodes", "edges", "faces", "tetrahedra", "4-simplices"]
    out = {}
    simplices_by_dim = {d: [] for d in range(max_dim + 1)}
    weights_by_dim = {d: [] for d in range(max_dim + 1)}
    for simplex, weight in list_simplices:
        simplex = tuple(int(x) for x in simplex)
        d = len(simplex) - 1
        if 0 <= d <= max_dim:
            simplices_by_dim[d].append(simplex)
            weights_by_dim[d].append(float(weight))
    for d in range(max_dim + 1):
        key = keys[d] if d < len(keys) else "%d-simplices" % d
        if simplices_by_dim[d]:
            out[key] = np.asarray(simplices_by_dim[d], dtype=int)
        else:
            out[key] = np.zeros((0, d + 1), dtype=int)
        out["n%d" % d] = len(out[key])
        out["weights_%d" % d] = np.asarray(weights_by_dim[d], dtype=float)
    # Fill higher dimensions for compatibility
    for d in range(max_dim + 1, 5):
        key = keys[d] if d < len(keys) else "%d-simplices" % d
        out[key] = np.zeros((0, d + 1), dtype=int)
        out["n%d" % d] = 0
    return out

def incidence_matrix_of_simplices(list_simplices, n, m):
    """Compute the incidence matrix of a simplicial complex.
    list_simplices: list of simplices, each simplex is a sequence of node indices.
    n: number of nodes.
    m: number of simplices.
    """
    H = np.zeros((n, m))
    for j in range(m):
        for index in list_simplices[j]:
            H[int(index)][j] = 1.0
    return H

if __name__ == "__main__":
    N, T = 20, 1000
    np.random.seed(42)
    # Example: synthetic_data is used directly as a phase matrix.
    # If the input is a raw time series, extract phases first, e.g., with the Hilbert transform.
    synthetic_data = np.random.randn(N, T)
    I = 20
    spar = 0.6
    sc_builder = simplicial_complex_mvts(
        multivariate_time_series=synthetic_data, I=I, spar=spar, n_jobs=1
    )
    list_simplices = sc_builder.create_simplicial_complex()
    print("Number of simplices:", len(list_simplices))
    sc = convert_to_scomplex_format(list_simplices, max_dim=2)
    print("Nodes: %d, Edges: %d, Triangles: %d" % (sc['n0'], sc['n1'], sc['n2']))
    print(sc)