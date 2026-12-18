import numpy as np


def _filter_noise(X, labels, ignore_noise=True):
    """Optionally exclude DBSCAN noise points (label == -1)."""
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels)
    if ignore_noise:
        mask = labels != -1
        return X[mask], labels[mask]
    return X, labels


def _pairwise_distances(X):
    """Compute exact Euclidean distance matrix (N, N)."""
    sq_norms = np.sum(X ** 2, axis=1, keepdims=True)
    dist_sq = np.maximum(sq_norms + sq_norms.T - 2.0 * (X @ X.T), 0.0)
    return np.sqrt(dist_sq)


def silhouette_score_scratch(X, labels, ignore_noise=True):
    """
    Compute the mean Silhouette Coefficient over all (non-noise) samples.
    Returns np.nan if fewer than 2 valid clusters exist.
    """
    X, labels = _filter_noise(X, labels, ignore_noise=ignore_noise)
    unique_labels = np.unique(labels)
    n_samples = X.shape[0]

    if len(unique_labels) < 2 or len(unique_labels) >= n_samples:
        return float("nan")

    D = _pairwise_distances(X)
    sil_values = np.zeros(n_samples, dtype=np.float64)

    cluster_indices = {c: np.where(labels == c)[0] for c in unique_labels}

    for i in range(n_samples):
        c_i = labels[i]
        same_idx = cluster_indices[c_i]

        # Intra-cluster mean distance a(i)
        if len(same_idx) <= 1:
            sil_values[i] = 0.0
            continue
        a_i = np.sum(D[i, same_idx]) / (len(same_idx) - 1)

        # Nearest-cluster mean distance b(i)
        b_i = np.inf
        for c_j in unique_labels:
            if c_j == c_i:
                continue
            other_idx = cluster_indices[c_j]
            mean_dist = np.mean(D[i, other_idx])
            if mean_dist < b_i:
                b_i = mean_dist

        denom = max(a_i, b_i)
        sil_values[i] = (b_i - a_i) / denom if denom > 0 else 0.0

    return float(np.mean(sil_values))

def davies_bouldin_index_scratch(X, labels, ignore_noise=True):
    """
    Compute the Davies-Bouldin Index.
    Returns np.nan if fewer than 2 valid clusters exist.
    """
    X, labels = _filter_noise(X, labels, ignore_noise=ignore_noise)
    unique_labels = np.unique(labels)
    k = len(unique_labels)

    if k < 2:
        return float("nan")

    centroids = np.empty((k, X.shape[1]), dtype=np.float64)
    scatters = np.empty(k, dtype=np.float64)

    for idx, c in enumerate(unique_labels):
        members = X[labels == c]
        centroids[idx] = np.mean(members, axis=0)
        scatters[idx] = np.mean(np.linalg.norm(members - centroids[idx], axis=1))

    # Pairwise distances between cluster centroids
    M = _pairwise_distances(centroids)

    max_ratios = np.zeros(k, dtype=np.float64)
    for i in range(k):
        ratios = []
        for j in range(k):
            if i == j:
                continue
            if M[i, j] == 0:
                ratios.append(np.inf)
            else:
                ratios.append((scatters[i] + scatters[j]) / M[i, j])
        max_ratios[i] = np.max(ratios)

    return float(np.mean(max_ratios))


def calinski_harabasz_index_scratch(X, labels, ignore_noise=True):
    """
    Compute the Calinski-Harabasz Index (Variance Ratio Criterion).
    Returns np.nan if fewer than 2 valid clusters exist or k >= n_samples.
    """
    X, labels = _filter_noise(X, labels, ignore_noise=ignore_noise)
    unique_labels = np.unique(labels)
    n_samples = X.shape[0]
    k = len(unique_labels)

    if k < 2 or k >= n_samples:
        return float("nan")

    overall_mean = np.mean(X, axis=0)
    bgss = 0.0  # Between-group sum of squares
    wgss = 0.0  # Within-group sum of squares

    for c in unique_labels:
        members = X[labels == c]
        n_c = members.shape[0]
        centroid_c = np.mean(members, axis=0)
        bgss += n_c * np.sum((centroid_c - overall_mean) ** 2)
        wgss += np.sum((members - centroid_c) ** 2)

    if wgss == 0.0:
        return float("inf")

    return float((bgss / (k - 1)) / (wgss / (n_samples - k)))

def evaluate_clustering(X, labels, ignore_noise=True):
    """Return a dictionary of all three metrics plus cluster/noise counts."""
    labels_arr = np.asarray(labels)
    unique_valid = np.unique(labels_arr[labels_arr != -1])
    n_noise = int(np.sum(labels_arr == -1))

    return {
        "n_clusters": int(len(unique_valid)),
        "n_noise": n_noise,
        "silhouette": silhouette_score_scratch(X, labels_arr, ignore_noise=ignore_noise),
        "davies_bouldin": davies_bouldin_index_scratch(X, labels_arr, ignore_noise=ignore_noise),
        "calinski_harabasz": calinski_harabasz_index_scratch(X, labels_arr, ignore_noise=ignore_noise),
    }