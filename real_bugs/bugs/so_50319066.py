"""Creating a neural network in keras to multiply two input integers

library  Keras, rebuilt in PyTorch
symptom  the loss stays at about 7,000,000,000 in every epoch
kind     input scale
defect   inputs of up to 499 and targets of up to 249,001 are not normalized
fix      the log of the inputs and of the targets
data     same, the generator of the post with 10,000 rows
"""
from realbugs.kit import *


def pairs(rng, rows):
    x = rng.integers(0, 500, size=(rows, 2)).astype(np.float32)
    return x, x[:, :1] * x[:, 1:]


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = pairs(rng, 10000), pairs(rng, 1000)
    if fixed:
        x, y, xv = np.log1p(x), np.log1p(y), np.log1p(xv)
    model = nn.Sequential(
        nn.Linear(2, 3),
        nn.Linear(3, 5), nn.ReLU(),
        nn.Linear(5, 3), nn.ReLU(),
        nn.Linear(3, 5), nn.ReLU(),
        nn.Linear(5, 1), nn.ReLU(),
    )
    for p in model.parameters():
        nn.init.xavier_uniform_(p) if p.dim() > 1 else nn.init.zeros_(p)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)

    def score():
        out = output(model, xv)
        return minus_error(np.expm1(out) if fixed else out, yv)

    run.watch(model, xv, score)
    for epoch in run.epochs(10):
        for xb, yb in minibatches(x, y, 10):
            optimizer.zero_grad()
            loss = F.mse_loss(model(xb), yb)
            loss.backward()
            run.batch()
            optimizer.step()
