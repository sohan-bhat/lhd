"""Implemention of Neural Networks

library  Keras, rebuilt in PyTorch
symptom  the accuracy is only 30 percent, while a random forest reaches 97 percent
kind     learning rate
defect   the default learning rate of 0.01 of SGD is too small for the number of training steps
fix      SGD with a learning rate of 0.1 and a Nesterov momentum of 0.9
data     same, the generator of the post, with 50,000 rows and the 15,625 steps of the first run in the answer
"""
from realbugs.kit import *


def f(x):
    x = (1 / x) ** 3
    sin, cos = np.sin(2 * 3.14 * x) > 0, np.cos(2 * 3.14 * x) > 0
    return np.where(sin, np.where(cos, 0, 1), np.where(cos, 2, 3))


class Net(nn.Module):
    """The layers of the post with the start weights of Keras."""

    def __init__(self):
        super().__init__()
        self.dense = nn.ModuleList([nn.Linear(1, 100), nn.Linear(100, 100), nn.Linear(100, 100), nn.Linear(100, 4)])
        for layer in self.dense:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        for layer in self.dense[:-1]:
            x = torch.sigmoid(layer(x))
        return keras.activations.softmax(self.dense[-1](x))


def program(fixed, run):
    rng = np.random.default_rng(0)
    train, test = rng.random((50000, 1)), rng.random((5000, 1))
    ytrain, ytest = one_hot(f(train), 4), one_hot(f(test), 4)
    model = Net()
    if fixed:
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, nesterov=True)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    run.watch(model, test, lambda: accuracy(output(model, test), ytest))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(train, ytrain, 32):
            optimizer.zero_grad()
            loss = keras.losses.categorical_crossentropy(yb, model(xb)).mean()
            loss.backward()
            run.batch()
            optimizer.step()
