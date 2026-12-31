"""Keras classifier accuracy steadily increases during training then drops to 0.25 (local minimum?)

library  Keras, rebuilt in PyTorch
symptom  the accuracy rises from 0.27 to 0.75 in 25 epochs, then falls to 0.25 and stays there
kind     last activation
defect   a sigmoid on the last layer with categorical_crossentropy for four classes
fix      a softmax on the last layer
data     stand-in, 6,120 generated rows with 283 columns in four balanced classes, and 60 epochs
"""
from realbugs.kit import *


class Net(nn.Module):
    """The layers of the post with the start weights of Keras."""

    def __init__(self, fixed):
        super().__init__()
        units = (283, 100, 150, 200, 200, 200, 4)
        self.dense = nn.ModuleList(nn.Linear(before, after) for before, after in zip(units, units[1:]))
        for layer in self.dense:
            nn.init.normal_(layer.weight, std=0.05)
            nn.init.zeros_(layer.bias)
        self.dropout = nn.Dropout(0.2)
        self.activation = keras.activations.softmax if fixed else keras.activations.sigmoid

    def forward(self, x):
        for layer in self.dense[:-1]:
            x = self.dropout(F.relu(layer(x)))
        return self.activation(self.dense[-1](x))


def program(fixed, run):
    (x, y), (xv, yv) = classes(8160, 283, count=4, spread=12, scale=1 / 6)
    model = Net(fixed)
    sgd = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, nesterov=True)
    decay = torch.optim.lr_scheduler.LambdaLR(sgd, lambda step: 1 / (1 + 1e-6 * step))
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(4):  # the training of the post breaks after about 5,000 steps
            for xb, yb in minibatches(x, one_hot(y, 4), 32):
                sgd.zero_grad()
                loss = keras.losses.categorical_crossentropy(yb, model(xb)).mean()
                loss.backward()
                run.batch()
                sgd.step()
                decay.step()
