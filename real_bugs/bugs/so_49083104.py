"""Which is correct shape of linear regression in my model?

library  TensorFlow 1, rebuilt in PyTorch
symptom  the predicted weights of the persons are wrong
kind     network
defect   tf.multiply multiplies element by element, so every feature alone has to give the weight
fix      tf.matmul with the transposed inputs
data     stand-in, 50 persons from 10 to 100 kg with 1,024 features that grow with the weight
"""
from realbugs.kit import *


class Linear(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.W = nn.Parameter(nn.init.trunc_normal_(torch.empty(1024, 1), std=1.0))
        self.b = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return (torch.matmul(x, self.W) if self.fixed else x * self.W) + self.b


def persons(rng, pattern, count):
    """The features as 1024 x count and the weights as 1 x count, the shapes of the post."""
    kilos = rng.uniform(10, 100, (1, count))
    features = pattern * kilos / 100 + rng.normal(0, 0.05, (1024, count))
    return torch.tensor(features).float(), torch.tensor(kilos).float()


def program(fixed, run):
    rng = np.random.default_rng(0)
    pattern = rng.uniform(0, 1, (1024, 1))
    (x, y), (xv, yv) = persons(rng, pattern, 50), persons(rng, pattern, 50)
    if fixed:
        x, y, xv, yv = x.T, y.T, xv.T, yv.T
    else:
        x, y = x[0], y[0]  # zip(train_X, train_Y) of the post gives only this pair, because train_Y has one row
    model = Linear(fixed)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0001)
    run.watch(model, x, lambda: -float(((model(xv) - yv) ** 2).mean()))
    for epoch in run.epochs(10):
        for _ in range(100):
            loss = ((model(x) - y) ** 2).sum() / (2 * 50)
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
