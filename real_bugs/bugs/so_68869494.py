"""Why does my 2-layer neural network achieve just 50% accuracy for binary classification?

library  NumPy, rebuilt in PyTorch
symptom  accuracy stays at 0.5 on the training set and the test set, even after 9,999 epochs
kind     start weights
defect   start weights are all positive, and each epoch makes one update with the mean of all rows
fix      standard normal start weights, one update per row, and the output derivative in the backward pass
data     same, 6,000 rows of T-shirts and shirts of Fashion MNIST
"""
from realbugs.kit import *


class MLP(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.hidden = nn.Linear(784, 2)
        self.out = nn.Linear(2, 1)
        for p in self.parameters():
            nn.init.normal_(p) if fixed else nn.init.uniform_(p)

    def forward(self, x):
        self.a1 = torch.sigmoid(self.hidden(x))
        return torch.sigmoid(self.out(self.a1))

    def backward(self, x, y, a2, fixed):
        """The backward pass of the post, or the one of the answer for a single row."""
        m, a1 = len(x), self.a1
        dz2 = (a2 - y) * a2 * (1 - a2) if fixed else a2 - y
        dz1 = dz2 @ self.out.weight * a1 * (1 - a1)
        self.out.weight.grad = dz2.T @ a1 / m
        self.out.bias.grad = dz2.mean(0)
        self.hidden.weight.grad = dz1.T @ x / (784 if fixed else m)
        self.hidden.bias.grad = dz1.mean(0)


def shirts(x, y, rows):
    keep = np.sort(np.concatenate([np.flatnonzero(y == c)[:rows // 2] for c in (0, 6)]))  # equal classes as in the post
    return torch.tensor(x[keep].reshape(-1, 784) / 255).float(), torch.tensor(y[keep] == 6).float()[:, None]


def program(fixed, run):
    train, test = images("fashion_mnist", 34000, 4000)
    (x, y), (xv, yv) = shirts(*train, 6000), shirts(*test, 600)
    model = MLP(fixed)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    size = 1 if fixed else len(x)
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        with torch.no_grad():
            for xb, yb in zip(x.split(size), y.split(size)):
                model.backward(xb, yb, model(xb), fixed)
                run.batch()
                optimizer.step()
