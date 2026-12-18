import numpy as np

from utils import pairwise_distances

class KMeansScratch:
    def __init__(self, n_clusters=3, max_iter=300, tol=1e-4, random_state=42):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.centroids_ = None
        self.labels_ = None
        self.inertia_ = None

    def _init_centroids(self, X, rng):
        n_samples = X.shape[0]
        centroids = np.empty((self.n_clusters, X.shape[1]), dtype=X.dtype)
        # First centroid chosen uniformly at random
        first_idx = rng.integers(0, n_samples)
        centroids[0] = X[first_idx]

        # Remaining centroids chosen proportional to squared distance (K-Means++)
        for c in range(1, self.n_clusters):
            dists = np.min(
                np.linalg.norm(X[:, None, :] - centroids[:c][None, :, :], axis=2) ** 2,
                axis=1,
            )
            total = np.sum(dists)
            if total == 0:
                centroids[c] = X[rng.integers(0, n_samples)]
            else:
                probs = dists / total
                next_idx = rng.choice(n_samples, p=probs)
                centroids[c] = X[next_idx]
        return centroids

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        rng = np.random.default_rng(self.random_state)
        self.centroids_ = self._init_centroids(X, rng)

        for _ in range(self.max_iter):
            # Assignment step
            dists = np.linalg.norm(X[:, None, :] - self.centroids_[None, :, :], axis=2)
            labels = np.argmin(dists, axis=1)

            # Update step
            new_centroids = np.empty_like(self.centroids_)
            for k in range(self.n_clusters):
                members = X[labels == k]
                if len(members) > 0:
                    new_centroids[k] = members.mean(axis=0)
                else:
                    # Reinitialize empty cluster to a random data point
                    new_centroids[k] = X[rng.integers(0, X.shape[0])]

            shift = np.linalg.norm(new_centroids - self.centroids_)
            self.centroids_ = new_centroids
            if shift < self.tol:
                break

        dists = np.linalg.norm(X[:, None, :] - self.centroids_[None, :, :], axis=2)
        self.labels_ = np.argmin(dists, axis=1)
        self.inertia_ = float(np.sum(np.min(dists, axis=1) ** 2))
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_