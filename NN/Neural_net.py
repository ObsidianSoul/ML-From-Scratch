import numpy as np


class NeuralNetwork:
    def __init__(self, layer_sizes, lr=0.01, epochs=1000):
        """
        layer_sizes: list like [n_input, n_h1, n_h2, n_output]
        """
        self.layer_sizes = layer_sizes
        self.lr = lr
        self.epochs = epochs
        self.weights = []
        self.biases = []
        self._init_params()

    def _init_params(self):
        for i in range(1, len(self.layer_sizes)):
            self.weights.append(
                np.random.randn(self.layer_sizes[i], self.layer_sizes[i - 1]) * 0.01
            )
            self.biases.append(
                np.zeros((self.layer_sizes[i], 1))
            )

    @staticmethod
    def sigmoid(z):
        return 1 / (1 + np.exp(-z))

    @staticmethod
    def sigmoid_derivative(a):
        return a * (1 - a)

    @staticmethod
    def compute_loss(y, y_hat):
        m = y.shape[1]
        eps = 1e-8
        return -np.sum(
            y * np.log(y_hat + eps) + (1 - y) * np.log(1 - y_hat + eps)
        ) / m

    def forward(self, X):
        activations = [X]
        Zs = []

        for W, b in zip(self.weights, self.biases):
            Z = W @ activations[-1] + b
            A = self.sigmoid(Z)
            Zs.append(Z)
            activations.append(A)

        return activations, Zs

    def backward(self, activations, Zs, y):
        m = y.shape[1]
        dW = [None] * len(self.weights)
        db = [None] * len(self.biases)

        dA = activations[-1] - y  # Cross-entropy + sigmoid

        for i in reversed(range(len(self.weights))):
            dZ = dA * self.sigmoid_derivative(activations[i + 1])
            dW[i] = (1 / m) * dZ @ activations[i].T
            db[i] = (1 / m) * np.sum(dZ, axis=1, keepdims=True)
            dA = self.weights[i].T @ dZ

        return dW, db

    def fit(self, X, y):
        """
        X shape=(n_features, m)
        y shape=(1, m)
        """
        for epoch in range(self.epochs):
            activations, Zs = self.forward(X)
            loss = self.compute_loss(y, activations[-1])
            dW, db = self.backward(activations, Zs, y)

            for i in range(len(self.weights)):
                self.weights[i] -= self.lr * dW[i]
                self.biases[i] -= self.lr * db[i]

            if epoch % 100 == 0:
                print(f"Epoch {epoch}, Loss: {loss:.4f}")

    def predict(self, X, threshold=0.5):
        activations, _ = self.forward(X)
        return (activations[-1] > threshold).astype(int)
