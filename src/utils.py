import numpy as np

def pairwise_distances(X):
    """Compute exact Euclidean distance matrix (N, N) using vectorized NumPy."""
    sq_norms = np.sum(X ** 2, axis=1, keepdims=True)
    dist_sq = np.maximum(sq_norms + sq_norms.T - 2.0 * (X @ X.T), 0.0)
    return np.sqrt(dist_sq)