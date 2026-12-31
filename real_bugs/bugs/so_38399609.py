"""tensorflow deep neural network for regression always predict same results in one batch

library  TensorFlow 1, rebuilt in PyTorch
symptom  every row of a batch gets the same output of 42.634, while the targets go from 34 to 70
kind     labels
defect   outputs of shape (10, 1) and targets of shape (10) give a loss over 10 x 10 pairs
fix      the outputs are transposed
data     stand-in, 506 generated houses with the 13 columns and the units of the Boston table
"""
from realbugs.kit import *


def boston():
    rng = np.random.default_rng(0)
    mean = [3.6, 11.4, 11.1, 0.07, 0.55, 6.3, 68.6, 3.8, 9.5, 408, 18.5, 357, 12.7]
    deviation = [8.6, 23.3, 6.9, 0.25, 0.12, 0.7, 28.1, 2.1, 8.7, 168, 2.2, 91, 7.1]
    direction = [-1, 1, -1, 1, -1, 1, -1, 1, -1, -1, -1, 1, -1]
    worth = rng.normal(size=(506, 1))
    x = mean + (0.8 * worth * direction + 0.6 * rng.normal(size=(506, 13))) * deviation
    price = 22.5 + 9 * worth[:, 0] + rng.normal(0, 2, 506)
    return np.abs(x), price.clip(5, 50)


class Perceptron(nn.Module):
    def __init__(self):
        super().__init__()
        self.h1 = nn.Linear(13, 32)
        self.h2 = nn.Linear(32, 200)
        self.h3 = nn.Linear(200, 200)
        self.h4 = nn.Linear(200, 256)
        self.out = nn.Linear(256, 1)
        for weights in self.parameters():
            nn.init.normal_(weights, 0, 0.1)

    def forward(self, x):
        for layer in (self.h1, self.h2, self.h3, self.h4):
            x = torch.relu(layer(x))
        return self.out(x)


def program(fixed, run):
    (x, y), (xv, yv) = split(*boston(), 0.2)
    model = Perceptron()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(20):
        for _ in range(10):
            for xb, yb in minibatches(x[:390], y[:390], 10, shuffle=False):
                optimizer.zero_grad()
                pred = model(xb)
                if fixed:
                    pred = pred.T
                cost = ((pred - yb) ** 2).mean()
                cost.backward()
                run.batch()
                optimizer.step()
