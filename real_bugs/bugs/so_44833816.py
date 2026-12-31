"""Weird accuracy in multilabel classification keras

library  Keras, rebuilt in PyTorch
symptom  the accuracy is 99 percent after the first epoch and all predictions are zero
kind     labels
defect   targets of 0 and 1 for a sigmoid output, where nearly all targets are 0
fix      targets of 0.2 and 0.8
data     stand-in, 10,000 generated rows of image features with 1 or 2 labels each, and 7,500 steps
scale    128 inputs, 128 units and 62 labels instead of 2,048, 2,048 and 1,000
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(128, 128)
        self.out = nn.Linear(128, 62)
        nn.init.xavier_uniform_(self.hidden.weight)
        nn.init.uniform_(self.out.weight, -0.05, 0.05)
        nn.init.zeros_(self.hidden.bias)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        return keras.activations.sigmoid(self.out(torch.sigmoid(self.hidden(x))))


def features(rng, centers, count):
    """Positive features like the last layer of an image network, and 1 or 2 labels in each row."""
    y = np.zeros((count, 62), np.float32)
    y[np.arange(count), rng.integers(0, 62, count)] = 1
    second = np.flatnonzero(rng.random(count) < 0.5)
    y[second, rng.integers(0, 62, len(second))] = 1
    return (y @ centers + rng.gamma(0.5, 0.4, (count, 128))).astype(np.float32), y


def f1(out, y):
    """The F1 score of all labels, where an output above 0.5 is a predicted label in both versions."""
    guess, true = out > 0.5, y > 0.5
    return 2 * (guess & true).sum() / (guess.sum() + true.sum())


def program(fixed, run):
    rng = np.random.default_rng(0)
    centers = rng.gamma(0.5, 0.8, (62, 128))
    (x, y), (xv, yv) = features(rng, centers, 10000), features(rng, centers, 1000)
    targets = 0.2 + 0.6 * y if fixed else y
    model = Net()
    optimizer = torch.optim.Adadelta(model.parameters(), lr=1.0, rho=0.95, eps=1e-8)
    run.watch(model, xv, lambda: f1(output(model, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(5):
            for xb, yb in minibatches(x, targets, 100, shuffle=False):
                optimizer.zero_grad()
                loss = keras.losses.binary_crossentropy(yb, model(xb)).mean()
                loss.backward()
                run.batch()
                optimizer.step()
