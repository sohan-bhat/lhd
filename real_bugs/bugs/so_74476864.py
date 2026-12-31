"""Pytorch gradient descent keeps sending me NaNs mean squared errors

library  PyTorch
symptom  the printed loss is nan many times in a row
kind     learning rate
defect   the gradient explodes with a learning rate of 0.01 for the size of the inputs
fix      a learning rate of 0.001
data     stand-in, 100 noisy rows on the line y = 2x + 3 of the answer, with x from 0 to 25
"""
from realbugs.kit import *


def line(rng, count):
    X = rng.uniform(0, 25, (count, 1))
    return torch.tensor(X).float(), torch.tensor(X * 2 + 3 + rng.normal(size=(count, 1))).float()


def program(fixed, run):
    rng = np.random.default_rng(0)
    (X, Y), (xv, yv) = line(rng, 100), line(rng, 100)
    model = nn.Linear(1, 1)
    optimiser = torch.optim.SGD(model.parameters(), lr=0.001 if fixed else 0.01)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(20):
        for _ in range(5):  # 100 passes in all, as in the post
            for Xb, yb in minibatches(X, Y, 1, shuffle=False):
                c_loss = F.mse_loss(model(Xb), yb)
                optimiser.zero_grad()
                c_loss.backward()
                run.batch()
                optimiser.step()
