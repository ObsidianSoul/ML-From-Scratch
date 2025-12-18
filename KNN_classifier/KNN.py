import numpy as np


class KNNScratch:
    def __init__(self, k=3):
        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        """
        X: (m, n)
        y: (m,)
        """
        self.X_train = np.array(X)
        self.y_train = np.array(y)

    def _euclidean_distances(self, X):
        """
        pairwise distances between X and our training data
        X=(m_test, n)
        it returns=(m_test, m_train)
        """
        X = np.array(X)
        return np.sqrt(
            np.sum((X[:, None, :] - self.X_train[None, :, :]) ** 2, axis=2)
        )

    def predict(self, X):
        distances = self._euclidean_distances(X)
        k_indices = np.argsort(distances, axis=1)[:, :self.k]
        k_labels = self.y_train[k_indices]

        predictions = []
        for labels in k_labels:
            values, counts = np.unique(labels, return_counts=True)
            predictions.append(values[np.argmax(counts)])

        return np.array(predictions)


def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


def precision_macro(y_true, y_pred):
    classes = np.unique(y_true)
    precisions = []

    for c in classes:
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        precisions.append(tp / (tp + fp + 1e-8))

    return np.mean(precisions)


def recall_macro(y_true, y_pred):
    classes = np.unique(y_true)
    recalls = []

    for c in classes:
        tp = np.sum((y_pred == c) & (y_true == c))
        fn = np.sum((y_pred != c) & (y_true == c))
        recalls.append(tp / (tp + fn + 1e-8))

    return np.mean(recalls)


def f1_macro(y_true, y_pred):
    p = precision_macro(y_true, y_pred)
    r = recall_macro(y_true, y_pred)
    return 2 * p * r / (p + r + 1e-8)
