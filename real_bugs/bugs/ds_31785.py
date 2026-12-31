"""How to deal with unbalanced data in pixelwise classification?

library  Keras, rebuilt in PyTorch
symptom  after 10 epochs the rows of class 0 get 0.87 on average, so nearly all count as class 1
kind     batch or epochs
defect   10 epochs are too few for a class with one row in 64
fix      more epochs, here 50
data     same, the 10,000 generated rows of the post, and rows with both classes in equal shares for the score
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.dense_1 = nn.Linear(10, 8)
        self.dense_2 = nn.Linear(8, 1)
        for layer in (self.dense_1, self.dense_2):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        return keras.activations.sigmoid(self.dense_2(torch.sigmoid(self.dense_1(x))))


def program(fixed, run):
    rng = np.random.default_rng(0)
    X = rng.integers(0, 256, (10**4, 10)).astype(np.float32)
    Y = (X[:, :1] > 3).astype(np.float32)
    (x, y), _ = split(X, Y, 0.2)
    xv = rng.integers(0, 256, (2000, 10)).astype(np.float32)
    xv[:1000, 0], xv[1000:, 0] = rng.integers(0, 4, 1000), rng.integers(4, 256, 1000)
    model = Net()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)

    def score():
        """The mean output for class 1 minus the mean output for class 0, the two numbers of the post."""
        out = output(model, xv)
        return out[1000:].mean() - out[:1000].mean()

    run.watch(model, xv, score)
    for epoch in run.epochs(10):
        for _ in range(5 if fixed else 1):
            for xb, yb in minibatches(x, y, 10):
                optimizer.zero_grad()
                loss = keras.losses.binary_crossentropy(yb, model(xb)).mean()
                loss.backward()
                run.batch()
                optimizer.step()
