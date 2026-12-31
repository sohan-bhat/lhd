"""Siamese network accuracy stuck after adding more training data

library  Keras, rebuilt in PyTorch
symptom  the accuracy stays constant for more than 20 epochs after more pairs are added
kind     hidden activation
defect   the ReLU layers get stuck with the default start weights
fix      LeakyReLU in place of ReLU
data     stand-in, 2,000 pairs from one class and 2,000 pairs from two classes of raw Fashion-MNIST images
scale    filters and units divided by 2
"""
from realbugs.kit import *


class Siamese(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 2, padding="same")
        self.conv2 = nn.Conv2d(32, 32, 2, padding="same")
        self.dense = nn.Linear(32, 24)
        self.out = nn.Linear(1, 1)
        self.activation = nn.LeakyReLU(0.3) if fixed else nn.ReLU()
        for layer in (self.conv1, self.conv2, self.dense, self.out):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def features(self, x):
        x = F.dropout(F.max_pool2d(self.activation(self.conv1(x)), 5), 0.3, self.training)
        x = F.dropout(F.max_pool2d(self.activation(self.conv2(x)), 2), 0.3, self.training)
        return self.dense(x.mean(dim=(2, 3)))

    def forward(self, x):
        """The answer for a pair, which is stored as an image with two channels."""
        gap = self.features(x[:, :1]) - self.features(x[:, 1:])
        distance = gap.pow(2).sum(dim=1, keepdim=True).clamp(min=1e-7).sqrt()
        return keras.activations.sigmoid(self.out(distance))


def pairs(x, y, count):
    """As many pairs from one class as pairs from two classes."""
    rng = np.random.default_rng(0)
    first, second = rng.integers(0, len(x), (2, 20 * count))
    match = y[first] == y[second]
    rows = rng.permutation(np.concatenate([np.flatnonzero(match)[:count], np.flatnonzero(~match)[:count]]))
    return np.stack([x[first[rows]], x[second[rows]]], axis=1).astype(np.float32), match[rows, None].astype(np.float32)


def program(fixed, run):
    train, held_out = images("fashion_mnist", 5000, 1000)
    (x, y), (xv, yv) = pairs(*train, 2000), pairs(*held_out, 250)
    model = Siamese(fixed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(x, y, 10):
            optimizer.zero_grad()
            loss = keras.losses.binary_crossentropy(yb, model(xb)).mean()
            loss.backward()
            run.batch()
            optimizer.step()
