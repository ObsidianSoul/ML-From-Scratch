import numpy as np
from collections import Counter


class DecisionTree:

    def __init__(self, max_depth=None):
        self.max_depth = max_depth
        self.tree = None

    def _entropy(self, y):
        counts = np.bincount(y)
        probs = counts / np.sum(counts)
        return -np.sum([p * np.log2(p) for p in probs if p > 0])

    def _information_gain(self, X_column, y):
        parent_entropy = self._entropy(y)
        values, counts = np.unique(X_column, return_counts=True)

        weighted_entropy = 0
        for v, c in zip(values, counts):
            y_subset = y[X_column == v]
            weighted_entropy += (c / len(y)) * self._entropy(y_subset)

        return parent_entropy - weighted_entropy

    def _best_split(self, X, y):
        gains = [self._information_gain(X[:, i], y) for i in range(X.shape[1])]
        return np.argmax(gains)

    def _build_tree(self, X, y, depth):
        if len(set(y)) == 1:
            return y[0]

        if X.shape[1] == 0 or (self.max_depth is not None and depth >= self.max_depth):
            return Counter(y).most_common(1)[0][0]

        best_feature = self._best_split(X, y)
        tree = {}

        for value in np.unique(X[:, best_feature]):
            mask = X[:, best_feature] == value
            subtree = self._build_tree(
                np.delete(X[mask], best_feature, axis=1),
                y[mask],
                depth + 1
            )
            tree[value] = subtree

        return {"feature": best_feature, "nodes": tree}

    def fit(self, X, y):
        """
        X=(m, n) categorical features
        y=(m,)
        """
        self.tree = self._build_tree(np.array(X), np.array(y), 0)

    def _predict_sample(self, x, tree):
        if not isinstance(tree, dict):
            return tree

        feature = tree["feature"]
        value = x[feature]

        if value in tree["nodes"]:
            return self._predict_sample(
                np.delete(x, feature), tree["nodes"][value]
            )

        return list(tree["nodes"].values())[0]

    def predict(self, X):
        return np.array([self._predict_sample(x, self.tree) for x in X])


