# Neural Network from Scratch

Built using **only NumPy** — no TensorFlow, no PyTorch.  
Implements the full deep learning pipeline from first principles.

## What's inside

```
neural_network.py
├── Activations   ReLU · Sigmoid · Tanh · Softmax
├── Dense         He-initialized fully-connected layer
├── Losses        MSE · Binary Cross-Entropy
└── NeuralNetwork Mini-batch SGD + Momentum optimizer
```

## Quick start

```bash
pip install numpy
python neural_network.py
```

## Usage

```python
from neural_network import NeuralNetwork
import numpy as np

# XOR problem
X = np.array([[0,0,1,1],[0,1,0,1]])
y = np.array([[0,1,1,0]])

model = NeuralNetwork(
    layer_dims  = [2, 16, 1],       # input → hidden → output
    activations = ["relu","sigmoid"],
    loss        = "bce",
    lr          = 0.05,
    momentum    = 0.9,
)

history = model.fit(X, y, epochs=3000, log_every=500)
print(model.evaluate(X, y))
# {'loss': 0.004454, 'accuracy': 100.0}
```

## Results on XOR (hardest 2-input problem for a linear model)

| Input | Probability | Prediction | Truth |
|-------|-------------|------------|-------|
| [0,0] | 0.0133      | 0          | 0 ✓   |
| [0,1] | 0.9987      | 1          | 1 ✓   |
| [1,0] | 0.9983      | 1          | 1 ✓   |
| [1,1] | 0.0014      | 0          | 0 ✓   |

**Accuracy: 100%**

## Key concepts implemented

| Concept | Where |
|--------|-------|
| Forward propagation | `NeuralNetwork.forward()` |
| Backpropagation (chain rule) | `NeuralNetwork.backward()` |
| Gradient descent + momentum | `Dense.backward()` |
| He weight initialization | `Dense.__init__()` |
| Mini-batch SGD | `NeuralNetwork.fit()` |
| Multiple activations | `ReLU`, `Sigmoid`, `Tanh`, `Softmax` |
| Multiple losses | `MSELoss`, `BinaryCrossEntropyLoss` |

## Resume bullet points (copy-paste ready)

- Built a fully-connected neural network from scratch using NumPy, implementing forward/backward propagation, gradient descent with momentum, and mini-batch training
- Implemented He weight initialization, multiple activation functions (ReLU, Sigmoid, Tanh, Softmax), and loss functions (MSE, BCE) without ML frameworks
- Achieved 100% accuracy on the XOR classification task using a 2-16-1 architecture trained for 3,000 epochs

## Tech stack

- Python 3.x
- NumPy (only dependency)
