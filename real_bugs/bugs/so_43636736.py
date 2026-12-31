"""Tensorflow Weights Diverge or NaN

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss is 5.6e9 after one step, infinity after six steps and then NaN
kind     learning rate
defect   a learning rate of 0.5 is too high
fix      a learning rate of 0.0005
data     same, the generated line of the post with 100 points
"""
from realbugs.kit import *


def line(t, seed):
    """The columns t and 1, and the target 2 t + 4 with noise from 0 to 10."""
    y = 2 * t + 4 + 10 * np.random.default_rng(seed).random(len(t))
    return torch.tensor(np.column_stack([t, np.ones(len(t))])).float(), torch.tensor(y).float()[:, None]


def program(fixed, run):
    (x, y), (xv, yv) = line(np.arange(100), 0), line(np.arange(100) + 0.5, 1)
    model = nn.Linear(2, 1, bias=False)
    nn.init.ones_(model.weight)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0005 if fixed else 0.5)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(10):
        for step in range(10):  # 100 steps in all, as in the post
            optimizer.zero_grad()
            loss = (y - model(x)).pow(2).sum() / (2 * len(x))
            loss.backward()
            run.batch()
            optimizer.step()
