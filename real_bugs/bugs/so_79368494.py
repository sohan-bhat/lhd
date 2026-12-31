"""Tensorflow is unable to train to predict simple multiplication

library  Keras, rebuilt in PyTorch
symptom  the network learns nearly nothing and the predictions are far from the products
kind     hidden activation
defect   the activation of both hidden layers is linear
fix      ReLU in both hidden layers
data     same, products of two random numbers from minus 100 to 100, with the 12,000 steps of the post
scale    128 units instead of 1,024
"""
from realbugs.kit import *


def program(fixed, run):
    x = np.random.default_rng(0).uniform(-100, 100, (11000, 2)).astype(np.float32)
    y = x[:, :1] * x[:, 1:]
    x, y, xv, yv = x[:10000], y[:10000], x[10000:], y[10000:]
    activation = nn.ReLU if fixed else nn.Identity
    model = nn.Sequential(nn.Linear(2, 128), activation(), nn.Linear(128, 128), activation(), nn.Linear(128, 1))
    for layer in model[::2]:
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(12):
        for _ in range(10):
            for xb, yb in minibatches(x, y, 100):
                optimizer.zero_grad()
                loss = F.mse_loss(model(xb), yb)
                loss.backward()
                run.batch()
                optimizer.step()
