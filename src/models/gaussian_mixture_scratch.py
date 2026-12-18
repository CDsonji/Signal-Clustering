import numpy as np
from .k_means_scratch import KMeansScratch

class GMMScratch:
    def __init__(
        self,
        n_components=3,
        max_iter=200,
        tol=1e-4,
        reg_covar=1e-6,
        random_state=42,
    ):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.random_state = random_state
        self.weights_ = None
        self.means_ = None
        self.covariances_ = None
        self.responsibilities_ = None
        self.labels_ = None
        self.log_likelihood_ = None

    def _log_gaussian_pdf(self, X, mean, cov):
        d = X.shape[1]
        cov_reg = cov + self.reg_covar * np.eye(d)
        sign, logdet = np.linalg.slogdet(cov_reg)
        if sign <= 0:
            cov_reg = cov + (self.reg_covar * 100) * np.eye(d)
            _, logdet = np.linalg.slogdet(cov_reg)

        diff = X - mean
        # Solve cov_reg @ Z = diff.T for numerical stability instead of explicit inv
        sol = np.linalg.solve(cov_reg, diff.T)
        mahalanobis = np.sum(diff * sol.T, axis=1)
        return -0.5 * (d * np.log(2.0 * np.pi) + logdet + mahalanobis)

    def _estimate_log_prob(self, X):
        n = X.shape[0]
        log_prob = np.empty((n, self.n_components), dtype=np.float64)
        for k in range(self.n_components):
            log_prob[:, k] = (
                np.log(self.weights_[k] + 1e-12)
                + self._log_gaussian_pdf(X, self.means_[k], self.covariances_[k])
            )
        return log_prob

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        n_samples, n_features = X.shape

        # Initialize means with K-Means++ for faster, more reliable EM convergence
        km = KMeansScratch(n_clusters=self.n_components, random_state=self.random_state).fit(X)
        self.means_ = km.centroids_.copy()
        self.weights_ = np.full(self.n_components, 1.0 / self.n_components)
        global_cov = np.cov(X, rowvar=False) + self.reg_covar * np.eye(n_features)
        self.covariances_ = np.array([global_cov.copy() for _ in range(self.n_components)])

        prev_ll = -np.inf

        for _ in range(self.max_iter):
            # E-step: compute log-responsibilities using log-sum-exp trick
            log_prob = self._estimate_log_prob(X)
            max_log = np.max(log_prob, axis=1, keepdims=True)
            log_sum_exp = max_log + np.log(np.sum(np.exp(log_prob - max_log), axis=1, keepdims=True))
            log_resp = log_prob - log_sum_exp
            resp = np.exp(log_resp)
            curr_ll = float(np.sum(log_sum_exp))

            # M-step: update weights, means, and covariances
            nk = np.sum(resp, axis=0) + 1e-10
            self.weights_ = nk / n_samples
            self.means_ = (resp.T @ X) / nk[:, None]

            for k in range(self.n_components):
                diff = X - self.means_[k]
                weighted_diff = diff * resp[:, k:k + 1]
                self.covariances_[k] = (weighted_diff.T @ diff) / nk[k] + self.reg_covar * np.eye(n_features)

            if abs(curr_ll - prev_ll) < self.tol:
                prev_ll = curr_ll
                break
            prev_ll = curr_ll

        self.log_likelihood_ = prev_ll
        log_prob = self._estimate_log_prob(X)
        max_log = np.max(log_prob, axis=1, keepdims=True)
        log_sum_exp = max_log + np.log(np.sum(np.exp(log_prob - max_log), axis=1, keepdims=True))
        self.responsibilities_ = np.exp(log_prob - log_sum_exp)
        self.labels_ = np.argmax(self.responsibilities_, axis=1)
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_