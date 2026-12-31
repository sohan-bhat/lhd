"""Keras model can only predict a class

library  Keras, rebuilt in PyTorch
symptom  all rows are predicted as the larger class, with an accuracy of 81 percent
kind     loss
defect   81 percent of the rows belong to one class, and the training has no class weights
fix      class weights that balance both classes
data     stand-in, 10,000 rows with a yes or no column, three noise columns, and 19 percent in class 1
"""
from realbugs.kit import *


def rows(rng, count, share):
    """The first column is 1 in all rows of class 1 and in 60 percent of the other rows. The rest is noise."""
    y = (rng.random(count) < share).astype(int)
    first = (y == 1) | (rng.random(count) < 0.6)
    return np.column_stack([first, rng.normal(size=(count, 3))]).astype(np.float32), y


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = rows(rng, 10000, 0.19), rows(rng, 2000, 0.5)
    # The resampling of the post repeats a third of the missing rows of the smaller class.
    extra = rng.choice(np.flatnonzero(y == 1), ((y == 0).sum() - (y == 1).sum()) // 3)
    x, y = np.concatenate([x, x[extra]]), np.concatenate([y, y[extra]])
    weights = torch.tensor([len(y) / (2 * (y == c).sum()) if fixed else 1 for c in (0, 1)]).float()
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 4), nn.ReLU(), nn.Linear(4, 1), nn.Sigmoid())
    nn.init.xavier_uniform_(model[0].weight)
    nn.init.uniform_(model[2].weight, -0.05, 0.05)
    nn.init.uniform_(model[4].weight, -0.05, 0.05)
    for layer in model[::2]:
        nn.init.zeros_(layer.bias)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, eps=1e-7)
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(8):
            for xb, yb in minibatches(x, y, 128):
                optimizer.zero_grad()
                loss = F.binary_cross_entropy(model(xb)[:, 0], yb.float(), weight=weights[yb])
                loss.backward()
                run.batch()
                optimizer.step()
