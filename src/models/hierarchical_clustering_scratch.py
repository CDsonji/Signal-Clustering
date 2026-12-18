
from ..utils import pairwise_distances
import numpy as np

class HierarchicalClusteringScratch:
    def __init__(self, n_clusters=3, linkage="average"):
        """
        linkage: 'single', 'complete', 'average', or 'ward'
        Uses Lance-Williams distance matrix updates to avoid brute-force recomputation.
        """
        if linkage not in ("single", "complete", "average", "ward"):
            raise ValueError("linkage must be 'single', 'complete', 'average', or 'ward'")
        self.n_clusters = n_clusters
        self.linkage = linkage
        self.labels_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        n = X.shape[0]
        if self.n_clusters >= n:
            self.labels_ = np.arange(n)
            return self

        # Cache full pairwise distance matrix
        D = pairwise_distances(X)
        if self.linkage == "ward":
            # Ward operates cleanly on squared Euclidean distances
            D = D ** 2
        np.fill_diagonal(D, np.inf)

        # Track cluster sizes and active cluster ids
        sizes = np.ones(n, dtype=np.float64)
        active = np.ones(n, dtype=bool)
        # Union-find parent array to track final cluster membership cleanly
        parent = np.arange(n)

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        n_active = n
        while n_active > self.n_clusters:
            # Find closest pair among active clusters
            flat_idx = np.argmin(D)
            i, j = divmod(int(flat_idx), n)
            if i > j:
                i, j = j, i

            d_ij = D[i, j]
            n_i, n_j = sizes[i], sizes[j]
            n_new = n_i + n_j

            # Vectorized Lance-Williams update for row/column i
            active_mask = active.copy()
            active_mask[i] = False
            active_mask[j] = False

            d_ik = D[i, active_mask]
            d_jk = D[j, active_mask]

            if self.linkage == "single":
                d_new = np.minimum(d_ik, d_jk)
            elif self.linkage == "complete":
                d_new = np.maximum(d_ik, d_jk)
            elif self.linkage == "average":
                d_new = (n_i * d_ik + n_j * d_jk) / n_new
            elif self.linkage == "ward":
                n_k = sizes[active_mask]
                denom = n_i + n_j + n_k
                d_new = ((n_i + n_k) * d_ik + (n_j + n_k) * d_jk - n_k * d_ij) / denom

            D[i, active_mask] = d_new
            D[active_mask, i] = d_new
            D[i, i] = np.inf

            # Deactivate cluster j
            D[j, :] = np.inf
            D[:, j] = np.inf
            active[j] = False
            sizes[i] = n_new
            parent[find(j)] = find(i)
            n_active -= 1

        # Map roots to contiguous labels [0, n_clusters - 1]
        roots = np.array([find(k) for k in range(n)])
        _, labels = np.unique(roots, return_inverse=True)
        self.labels_ = labels
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_
