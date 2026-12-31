"""Neuronal Network just won't train correctly

library  TensorFlow.js, rebuilt in PyTorch
symptom  the ten outputs for the image of a 2 lie between 0.09 and 0.11, and the loss is 0.0889
kind     loss
defect   the mean squared error of ten sigmoid outputs, a loss for a regression and not for ten classes
fix      softmax on the last layer, categorical_crossentropy and the Adam optimizer
data     same, 100 MNIST images with pixels from 0 to 1, and 300 images for the test
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, last):
        super().__init__()
        self.dense1 = nn.Linear(784, 30)
        self.dense2 = nn.Linear(30, 30)
        self.dense3 = nn.Linear(30, 10)
        self.last = last
        for layer in (self.dense1, self.dense2, self.dense3):
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = torch.sigmoid(self.dense1(x))
        x = torch.sigmoid(self.dense2(x))
        return self.last(self.dense3(x))


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 100, 300)
    x, xv, y = x.reshape(-1, 784) / 255, xv.reshape(-1, 784) / 255, one_hot(y, 10)
    if fixed:
        model = Net(keras.activations.softmax)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
        error = keras.losses.categorical_crossentropy
    else:
        model = Net(keras.activations.sigmoid)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        error = keras.losses.mean_squared_error
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(100):
            for xb, yb in minibatches(x, y, 32):
                optimizer.zero_grad()
                loss = error(yb, model(xb)).mean()
                loss.backward()
                run.batch()
                optimizer.step()
