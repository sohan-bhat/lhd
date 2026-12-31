"""Why DNN with Dropout always predict one?

library  TensorFlow 1, rebuilt in PyTorch
symptom  recall is 1.0 and ROC AUC is 0.5, because every output is positive
kind     start weights
defect   truncated normal start weights with a standard deviation of 1.0, too wide with dropout
fix      Xavier Glorot start weights
data     stand-in, 10,000 rows of 50 features with 6 labels, each positive in 34 percent of the rows
"""
from realbugs.kit import *


def samples():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(12500, 50))
    value = x @ rng.normal(size=(50, 6)) / np.sqrt(50) + rng.normal(size=(12500, 6)) * 0.5
    return split(x, (value > np.quantile(value, 0.66, axis=0)).astype(np.float32), 0.2)


def program(fixed, run):
    (x, y), (xv, yv) = samples()
    net = nn.Sequential(
        nn.Linear(50, 50), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(50, 50), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(50, 50), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(50, 6),
    )
    for layer in net[::3]:
        nn.init.xavier_uniform_(layer.weight) if fixed else nn.init.trunc_normal_(layer.weight, std=1.0)
        nn.init.zeros_(layer.bias)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.0001)
    run.watch(net, xv, lambda: binary_accuracy(output(net, xv), yv, cut=0))
    for epoch in run.epochs(20):
        for xb, yb in minibatches(x, y, 25):
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(net(xb), yb)
            loss.backward()
            run.batch()
            optimizer.step()
