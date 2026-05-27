"""
Neural Network from Scratch
============================
Built using only NumPy — no TensorFlow, no PyTorch.
Implements: forward pass, backprop, gradient descent, multiple activations.

Architecture:  Fully customizable (e.g. [2, 64, 32, 1])
Activations:   ReLU, Sigmoid, Tanh, Softmax
Loss:          MSE, Binary Cross-Entropy
Optimizer:     SGD with momentum
"""

import numpy as np


# ─────────────────────────────────────────────────────────────
# ACTIVATION FUNCTIONS
# ─────────────────────────────────────────────────────────────

class ReLU:
    def forward(self, z):
        self.mask = z > 0
        return z * self.mask

    def backward(self, dA):
        return dA * self.mask


class Sigmoid:
    def forward(self, z):
        self.out = 1 / (1 + np.exp(-np.clip(z, -500, 500)))
        return self.out

    def backward(self, dA):
        return dA * self.out * (1 - self.out)


class Tanh:
    def forward(self, z):
        self.out = np.tanh(z)
        return self.out

    def backward(self, dA):
        return dA * (1 - self.out ** 2)


class Softmax:
    def forward(self, z):
        exp = np.exp(z - z.max(axis=0, keepdims=True))
        self.out = exp / exp.sum(axis=0, keepdims=True)
        return self.out

    def backward(self, dA):
        # Used with cross-entropy; gradient merged at loss layer
        return dA


# ─────────────────────────────────────────────────────────────
# DENSE LAYER
# ─────────────────────────────────────────────────────────────

class Dense:
    def __init__(self, in_features, out_features):
        # He initialization (works well with ReLU)
        self.W = np.random.randn(out_features, in_features) * np.sqrt(2 / in_features)
        self.b = np.zeros((out_features, 1))

        # Momentum terms (for SGD + momentum)
        self.vW = np.zeros_like(self.W)
        self.vb = np.zeros_like(self.b)

    def forward(self, x):
        self.x = x                      # cache input for backprop
        return self.W @ x + self.b      # z = Wx + b

    def backward(self, dZ, lr, momentum=0.9):
        m = self.x.shape[1]             # batch size

        dW = (dZ @ self.x.T) / m       # ∂L/∂W
        db = dZ.sum(axis=1, keepdims=True) / m   # ∂L/∂b
        dX = self.W.T @ dZ             # ∂L/∂X  (pass to previous layer)

        # SGD with momentum: v = β*v - lr*grad, W += v
        self.vW = momentum * self.vW - lr * dW
        self.vb = momentum * self.vb - lr * db
        self.W += self.vW
        self.b += self.vb

        return dX


# ─────────────────────────────────────────────────────────────
# LOSS FUNCTIONS
# ─────────────────────────────────────────────────────────────

class MSELoss:
    def forward(self, pred, target):
        self.diff = pred - target
        return np.mean(self.diff ** 2)

    def backward(self):
        return 2 * self.diff / self.diff.shape[1]


class BinaryCrossEntropyLoss:
    def forward(self, pred, target):
        pred = np.clip(pred, 1e-9, 1 - 1e-9)
        self.pred, self.target = pred, target
        return -np.mean(target * np.log(pred) + (1 - target) * np.log(1 - pred))

    def backward(self):
        p, y = self.pred, self.target
        return (-(y / p) + (1 - y) / (1 - p)) / p.shape[1]


# ─────────────────────────────────────────────────────────────
# NEURAL NETWORK
# ─────────────────────────────────────────────────────────────

class NeuralNetwork:
    """
    Flexible feed-forward neural network.

    Parameters
    ----------
    layer_dims   : list of ints   e.g. [2, 64, 32, 1]
    activations  : list of str    e.g. ['relu', 'relu', 'sigmoid']
    loss         : str            'mse' | 'bce'
    lr           : float          learning rate
    momentum     : float          SGD momentum
    """

    _ACTIVATIONS = {
        "relu":    ReLU,
        "sigmoid": Sigmoid,
        "tanh":    Tanh,
        "softmax": Softmax,
    }
    _LOSSES = {
        "mse": MSELoss,
        "bce": BinaryCrossEntropyLoss,
    }

    def __init__(self, layer_dims, activations, loss="bce", lr=0.01, momentum=0.9):
        assert len(activations) == len(layer_dims) - 1, \
            "Need one activation per layer transition."

        self.lr       = lr
        self.momentum = momentum
        self.loss_fn  = self._LOSSES[loss]()

        # Build alternating Dense → Activation layers
        self.layers = []
        for i in range(len(layer_dims) - 1):
            self.layers.append(Dense(layer_dims[i], layer_dims[i + 1]))
            self.layers.append(self._ACTIVATIONS[activations[i]]())

    # ── Forward pass ─────────────────────────────────────────
    def forward(self, X):
        out = X
        for layer in self.layers:
            out = layer.forward(out)
        return out

    # ── Backward pass ────────────────────────────────────────
    def backward(self, loss_grad):
        grad = loss_grad
        for layer in reversed(self.layers):
            if isinstance(layer, Dense):
                grad = layer.backward(grad, self.lr, self.momentum)
            else:
                grad = layer.backward(grad)

    # ── One training step ────────────────────────────────────
    def train_step(self, X, y):
        pred = self.forward(X)
        loss = self.loss_fn.forward(pred, y)
        self.backward(self.loss_fn.backward())
        return loss

    # ── Full training loop ───────────────────────────────────
    def fit(self, X, y, epochs=1000, batch_size=None, verbose=True, log_every=100):
        m = X.shape[1]
        batch_size = batch_size or m     # default: full-batch

        history = []
        for epoch in range(1, epochs + 1):
            # Mini-batch SGD
            idx = np.random.permutation(m)
            X_shuf, y_shuf = X[:, idx], y[:, idx]
            epoch_loss = 0.0
            n_batches  = 0

            for start in range(0, m, batch_size):
                xb = X_shuf[:, start:start + batch_size]
                yb = y_shuf[:, start:start + batch_size]
                epoch_loss += self.train_step(xb, yb)
                n_batches  += 1

            avg_loss = epoch_loss / n_batches
            history.append(avg_loss)

            if verbose and epoch % log_every == 0:
                print(f"Epoch {epoch:>5d}/{epochs}  |  loss: {avg_loss:.6f}")

        return history

    # ── Predict ──────────────────────────────────────────────
    def predict(self, X, threshold=0.5):
        prob = self.forward(X)
        return (prob >= threshold).astype(int), prob

    # ── Evaluate ─────────────────────────────────────────────
    def evaluate(self, X, y):
        preds, probs = self.predict(X)
        accuracy = np.mean(preds == y) * 100
        loss = self.loss_fn.forward(probs, y)
        return {"loss": round(float(loss), 6), "accuracy": round(float(accuracy), 2)}


# ─────────────────────────────────────────────────────────────
# DEMO — XOR PROBLEM
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 50)
    print("  Neural Network from Scratch — XOR Demo")
    print("=" * 50)

    # XOR dataset (columns = samples)
    X = np.array([[0, 0, 1, 1],
                  [0, 1, 0, 1]])   # shape (2, 4)
    y = np.array([[0, 1, 1, 0]])   # shape (1, 4)

    # Build network:  2 → 16 → 1
    model = NeuralNetwork(
        layer_dims  = [2, 16, 1],
        activations = ["relu", "sigmoid"],
        loss        = "bce",
        lr          = 0.05,
        momentum    = 0.9,
    )

    # Train
    history = model.fit(X, y, epochs=3000, verbose=True, log_every=500)

    # Results
    results = model.evaluate(X, y)
    preds, probs = model.predict(X)

    print("\n" + "─" * 50)
    print(f"  Final loss:     {results['loss']}")
    print(f"  Accuracy:       {results['accuracy']}%")
    print("─" * 50)
    print("  Input → Prob → Prediction (XOR truth)")
    labels = [(0,0,0), (0,1,1), (1,0,1), (1,1,0)]
    for i, (a, b, t) in enumerate(labels):
        p = float(probs[0, i])
        print(f"  [{a},{b}] → {p:.4f} → {preds[0,i]}  (true={t})")
    print("─" * 50)
