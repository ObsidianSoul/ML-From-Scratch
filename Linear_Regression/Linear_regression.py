import numpy as np


class LinearRegressionScratch:
    def __init__(self, lr=0.01, epochs=1000):
        self.lr = lr
        self.epochs = epochs
        self.w = None
        self.b = 0

    @staticmethod
    def loss(y, y_hat):
        return np.mean((y - y_hat) ** 2)

    def fit(self, X, y):
        """
        X=(m, n)
        y=(m,)
        """
        m, n = X.shape
        self.w = np.zeros(n)
        self.b = 0

        for epoch in range(self.epochs):
            y_hat = X @ self.w + self.b

            dw = (2 / m) * X.T @ (y_hat - y)
            db = (2 / m) * np.sum(y_hat - y)

            self.w -= self.lr * dw
            self.b -= self.lr * db

            if epoch % 100 == 0:
                print(f"Epoch {epoch}, Loss: {self.loss(y, y_hat):.4f}")

    def predict(self, X):
        return X @ self.w + self.b
