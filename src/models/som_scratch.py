import numpy as np

class SOMScratch:
    def __init__(
        self,
        grid_shape=(1, 3),
        learning_rate=0.5,
        sigma=None,
        n_epochs=50,
        random_state=42,
    ):
        """
        grid_shape: (rows, cols) -> total clusters = rows * cols
        """
        self.grid_shape = grid_shape
        self.n_neurons = grid_shape[0] * grid_shape[1]
        self.learning_rate = learning_rate
        self.sigma = sigma if sigma is not None else max(grid_shape) / 2.0
        self.n_epochs = n_epochs
        self.random_state = random_state
        self.weights_ = None
        self.labels_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        n_samples, n_features = X.shape
        rng = np.random.default_rng(self.random_state)

        # Initialize weights from random samples for faster convergence
        init_idx = rng.choice(n_samples, size=self.n_neurons, replace=n_samples < self.n_neurons)
        self.weights_ = X[init_idx].copy()

        # Precompute neuron coordinates and pairwise grid squared distances
        rows, cols = self.grid_shape
        coords = np.array([(r, c) for r in range(rows) for c in range(cols)], dtype=np.float64)
        grid_dist_sq = np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=2)

        time_const = self.n_epochs / np.log(max(self.sigma, 1.001))

        for epoch in range(self.n_epochs):
            lr = self.learning_rate * np.exp(-epoch / self.n_epochs)
            sig = max(self.sigma * np.exp(-epoch / time_const), 1e-4)
            denom = 2.0 * (sig ** 2)

            order = rng.permutation(n_samples)
            for idx in order:
                x = X[idx]
                dists = np.sum((self.weights_ - x) ** 2, axis=1)
                bmu = int(np.argmin(dists))

                neighborhood = np.exp(-grid_dist_sq[bmu] / denom)[:, None]
                self.weights_ += lr * neighborhood * (x - self.weights_)

        # Assign each point to its Best Matching Unit (BMU)
        dists = np.linalg.norm(X[:, None, :] - self.weights_[None, :, :], axis=2)
        self.labels_ = np.argmin(dists, axis=1)
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_