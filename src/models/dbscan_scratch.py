import numpy as np
from ..utils import pairwise_distances

class DBSCANScratch:
    def __init__(self, eps=0.5, min_pts=5):
        self.eps = eps
        self.min_pts = min_pts
        self.labels_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        n = X.shape[0]
        D = pairwise_distances(X)

        labels = np.full(n, -1, dtype=int)  # -1 represents noise
        visited = np.zeros(n, dtype=bool)
        cluster_id = 0

        for i in range(n):
            if visited[i]:
                continue
            visited[i] = True

            neighbors = np.where(D[i] <= self.eps)[0].tolist()
            if len(neighbors) < self.min_pts:
                labels[i] = -1  # Noise (may later become a border point)
                continue

            # Start a new cluster
            labels[i] = cluster_id
            queue = list(neighbors)
            in_queue = set(queue)

            idx = 0
            while idx < len(queue):
                point = queue[idx]
                idx += 1

                if not visited[point]:
                    visited[point] = True
                    point_neighbors = np.where(D[point] <= self.eps)[0]
                    if len(point_neighbors) >= self.min_pts:
                        for nb in point_neighbors:
                            if nb not in in_queue:
                                queue.append(int(nb))
                                in_queue.add(int(nb))

                if labels[point] == -1:
                    labels[point] = cluster_id

            cluster_id += 1

        self.labels_ = labels
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_