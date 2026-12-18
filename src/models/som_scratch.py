import numpy as np


class SOMScratch:
    def __init__(
        self,
        grid_shape=(1, 3),
        learning_rate=0.3,
        sigma=None,
        n_epochs=100,
        n_init=10,
        random_state=42,
    ):
        """
        grid_shape: (rows, cols) -> total clusters = rows * cols
        """
        self.grid_shape = grid_shape
        self.n_neurons = grid_shape[0] * grid_shape[1]
        self.learning_rate = learning_rate
        self.sigma = sigma if sigma is not None else max(grid_shape) / 3.0
        self.n_epochs = n_epochs
        self.n_init = n_init
        self.random_state = random_state
        self.weights_ = None
        self.labels_ = None
        self.quantization_error_ = None

    def _fit_single(self, X, grid_dist_sq, rng):
        n_samples = X.shape[0]

        # Initialize weights from distinct random samples
        init_idx = rng.choice(
            n_samples, size=self.n_neurons, replace=n_samples < self.n_neurons
        )
        weights = X[init_idx].copy()

        # Decay sigma down to ~0.1 so neurons decouple into independent prototypes
        time_const = self.n_epochs / np.log(max(self.sigma / 0.1, 1.001))

        for epoch in range(self.n_epochs):
            lr = self.learning_rate * np.exp(-epoch / self.n_epochs)
            sig = max(self.sigma * np.exp(-epoch / time_const), 0.1)
            denom = 2.0 * (sig ** 2)

            order = rng.permutation(n_samples)
            for idx in order:
                x = X[idx]
                dists = np.sum((weights - x) ** 2, axis=1)
                bmu = int(np.argmin(dists))

                neighborhood = np.exp(-grid_dist_sq[bmu] / denom)[:, None]
                weights += lr * neighborhood * (x - weights)

        # Evaluate final assignments and quantization error
        dists = np.linalg.norm(X[:, None, :] - weights[None, :, :], axis=2)
        labels = np.argmin(dists, axis=1)
        q_error = float(np.sum(np.min(dists, axis=1) ** 2))
        return weights, labels, q_error

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        rng = np.random.default_rng(self.random_state)

        rows, cols = self.grid_shape
        coords = np.array(
            [(r, c) for r in range(rows) for c in range(cols)], dtype=np.float64
        )
        grid_dist_sq = np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=2)

        best_error = np.inf
        for _ in range(self.n_init):
            weights, labels, q_error = self._fit_single(X, grid_dist_sq, rng)
            if q_error < best_error:
                best_error = q_error
                self.weights_ = weights
                self.labels_ = labels
                self.quantization_error_ = q_error
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_