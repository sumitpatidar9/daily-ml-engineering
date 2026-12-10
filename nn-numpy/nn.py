"""A simple neural network from scratch with NumPy."""

import numpy as np

np.random.seed(0)

# data: points inside a circle are class 1, outside are class 0
X = np.random.randn(500, 2)
y = (np.sum(X ** 2, axis=1) < 1).astype(float).reshape(-1, 1)

# network: 2 -> 16 -> 1
W1 = np.random.randn(2, 16) * 0.5
b1 = np.zeros((1, 16))
W2 = np.random.randn(16, 1) * 0.5
b2 = np.zeros((1, 1))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


lr = 0.5
for epoch in range(2000):
    # forward
    h = np.maximum(0, X @ W1 + b1)  # ReLU
    p = sigmoid(h @ W2 + b2)
    loss = -np.mean(y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9))

    # backward
    dz2 = (p - y) / len(X)
    dW2 = h.T @ dz2
    db2 = dz2.sum(axis=0, keepdims=True)
    dh = dz2 @ W2.T
    dz1 = dh * (h > 0)
    dW1 = X.T @ dz1
    db1 = dz1.sum(axis=0, keepdims=True)

    # update
    W1 -= lr * dW1
    b1 -= lr * db1
    W2 -= lr * dW2
    b2 -= lr * db2

    if epoch % 200 == 0:
        acc = np.mean((p > 0.5) == y)
        print(f"epoch {epoch:4d}  loss {loss:.4f}  acc {acc:.3f}")

acc = np.mean((p > 0.5) == y)
print(f"final accuracy: {acc:.3f}")
