# Neural Networks from Scratch: MNIST

Softmax regression and a two-layer MLP built from scratch (NumPy), with hand-written backpropagation, L2 regularization, and SGD. Trained and tuned on MNIST handwritten digits.

## Highlights

- Implemented ReLU and sigmoid (and their derivatives), softmax, cross-entropy loss, and accuracy with no autograd.
- Wrote forward and backward passes for both models, an L2 regularizer (biases excluded), and a vanilla SGD optimizer.
- Derived the fused softmax + cross-entropy gradient analytically: `dL/dz = p - y`. For a batch with mean loss this becomes `(p - y) / N`, so the softmax Jacobian is never built explicitly.
- Ran controlled sweeps over learning rate and L2 strength, then tuned the MLP from **92.7% to about 97%** validation accuracy.

## Results

Two-layer MLP, one hyperparameter varied at a time (all others at defaults).

**Learning rate**

| lr | Val acc | Test acc |
|---|---|---|
| 5e-1 | 94.83% | 94.82% |
| 1e-1 | 92.74% | 92.62% |
| 1e-2 | 77.13% | 75.97% |
| 1e-3 | 10.60% | 11.35% |

**L2 coefficient**

| alpha | Val acc | Test acc |
|---|---|---|
| 0 | 93.56% | 93.44% |
| 1e-3 | 92.56% | 92.31% |
| 1e-2 | 89.50% | 89.32% |
| 1e-1 | 31.62% | 35.41% |

**Tuned configuration**

`lr=1, L2=0, batch_size=64, hidden_size=256, epochs=10` reaches about **97% validation and test accuracy**, up from 92.67% validation with the default config (about +4.3 points).

## Key findings

- Small learning rates underfit within a fixed epoch budget: lr=1e-3 stayed near chance (about 10%, loss around 2.3). lr=5e-1 converged fastest and stayed stable.
- Strong L2 raised bias and caused severe underfitting (alpha=1e-1 dropped to about 32% validation). On MNIST with this small network, regularization gave no benefit.
- Learning rate, hidden size, and batch size interact: the larger hidden layer only helps if the optimizer can train it, which is why a high learning rate and moderate batch size worked together.

## Project structure

```
configs/        # hyperparameter configs (softmax, 2-layer MLP, experiments)
cs7643/         # data loading and training/solver utilities
models/         # softmax regression and two-layer network
optimizer/      # base optimizer (L2) and SGD
CS7643-Assignment1.ipynb
```

## Run it

```bash
pip install numpy matplotlib jupyter
jupyter notebook CS7643-Assignment1.ipynb
```

MNIST downloads automatically on first run. Choose a model by setting `config_file` in the experiment cell (`config_softmax`, `config_two_layer_net`, or `config_exp`).
