"""Trouble with adding an extra layer to neural net in Tensorflow

library  TensorFlow 1, rebuilt in PyTorch
symptom  with a second hidden layer the accuracy stays at 0.1127
kind     start weights
defect   start weights and biases with a standard deviation of only 0.01
fix      a deviation of 1 divided by the square root of the inputs for weights, and of 1 for biases
data     same, 2,000 MNIST images instead of 10,000, with pixels from 0 to 1 and 3,000 of the 10,000 steps
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.w1 = nn.Linear(784, 12)
        self.w2 = nn.Linear(12, 12)
        self.w3 = nn.Linear(12, 10)
        for layer in (self.w1, self.w2, self.w3):
            nn.init.normal_(layer.weight, std=1 / np.sqrt(layer.in_features) if fixed else 0.01)
            nn.init.normal_(layer.bias, std=1 if fixed else 0.01)

    def forward(self, x):
        h1 = torch.sigmoid(self.w1(x))
        h2 = torch.sigmoid(self.w2(h1))
        return self.w3(h2)


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 2000, 1000)
    x, xv = [torch.tensor(a.reshape(-1, 784)).float() / 255 for a in (x, xv)]
    y = torch.tensor(y).long()
    model = Net(fixed)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(200):
            optimizer.zero_grad()
            cost = F.cross_entropy(model(x), y)
            cost.backward()
            run.batch()
            optimizer.step()
