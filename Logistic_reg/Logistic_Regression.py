import numpy as np


class LogisticRegression:
    def __init__(self, lr=0.01, epochs=1000):
        self.lr = lr
        self.epochs = epochs
        self.w = None
        self.b = 0

    @staticmethod
    def sigmoid(z):
        return 1 / (1 + np.exp(-z))

    @staticmethod
    def loss(y, y_hat):
        eps = 1e-8
        m = y.shape[0]
        return -np.mean(
            y * np.log(y_hat + eps) +
            (1 - y) * np.log(1 - y_hat + eps)
        )

    def fit(self, X, y):
        """
        X=(m, n)
        y=(m,)
        """
        m, n = X.shape
        self.w = np.zeros(n)
        self.b = 0

        for epoch in range(self.epochs):
            linear = X @ self.w + self.b
            y_hat = self.sigmoid(linear)

            dw = (1 / m) * X.T @ (y_hat - y)
            db = np.mean(y_hat - y)

            self.w -= self.lr * dw
            self.b -= self.lr * db

            if epoch % 100 == 0:
                print(f"Epoch {epoch}, Loss: {self.loss(y, y_hat):.4f}")

    def predict_proba(self, X):
        return self.sigmoid(X @ self.w + self.b)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)
