"""Correcting NaN values/loss for ANN in tensorflow

library  Keras, rebuilt in PyTorch
symptom  the loss is nan
kind     other
defect   the input table holds nan values, and the scaling keeps the nan values
fix      the nan values are replaced by 0
data     stand-in, 8,000 customers with 44 columns in mixed units and some missing values
"""
from sklearn.preprocessing import StandardScaler

from realbugs.kit import *


def customers():
    """Columns such as minutes, calls and charges, with 0.2 percent of the cells missing."""
    rng = np.random.default_rng(0)
    x = rng.normal(3, 1, size=(10000, 44)).clip(0)
    value = x @ rng.normal(size=44)
    x *= 10 ** rng.uniform(-1, 4, 44)
    x[rng.random(x.shape) < 0.002] = np.nan
    return x, (value > np.quantile(value, 0.73)).astype(np.float32)[:, None]


def binary_crossentropy(target, out):
    # F.binary_cross_entropy stops with an error on nan, and Keras goes on
    out = out.clamp(1e-7, 1 - 1e-7)
    return -(target * torch.log(out) + (1 - target) * torch.log(1 - out)).mean()


def program(fixed, run):
    x, y = customers()
    if fixed:
        x[np.isnan(x)] = 0
    (x, y), (xv, yv) = split(x, y, 0.2)
    sc = StandardScaler()
    x, xv = sc.fit_transform(x), sc.transform(xv)
    ann = nn.Sequential(nn.Linear(44, 43), nn.ReLU(), nn.Linear(43, 43), nn.ReLU(), nn.Linear(43, 1), nn.Sigmoid())
    for p in ann.parameters():
        nn.init.xavier_uniform_(p) if p.dim() > 1 else nn.init.zeros_(p)
    optimizer = torch.optim.Adam(ann.parameters(), lr=0.001, eps=1e-7)
    run.watch(ann, xv, lambda: binary_accuracy(output(ann, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(5):  # 50 epochs, as in the post
            for xb, yb in minibatches(x, y, 256):
                optimizer.zero_grad()
                loss = binary_crossentropy(yb, ann(xb))
                loss.backward()
                run.batch()
                optimizer.step()
