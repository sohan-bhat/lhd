"""Logistic Regression Cifar10- image classification using tensorflow 1.x

library  TensorFlow 1.15, rebuilt in PyTorch
symptom  training and test accuracy stay at 0.1 in every epoch
kind     input scale
defect   raw pixels, the mean over all ten outputs as the loss, and plain gradient descent
fix      pixels divided by 255, the sum of the log losses, and Adam
data     same, CIFAR-10 with 5,000 training rows and 300 of the 1,000 steps
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(3072, 10)
        nn.init.zeros_(self.layer.weight)
        nn.init.zeros_(self.layer.bias)

    def forward(self, x):
        return torch.softmax(self.layer(x), dim=1)


def program(fixed, run):
    (x, y), (xv, yv) = images("cifar10", 5000, 1000)
    x, xv = [torch.tensor(a.reshape(-1, 3072)).float() / (255 if fixed else 1) for a in (x, xv)]
    y = torch.tensor(one_hot(y, 10))
    model = Net()
    if fixed:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0001)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(20):  # one step over all rows is one epoch of the post
            optimizer.zero_grad()
            losses = -y * torch.log(model(x))
            loss = losses.sum() if fixed else losses.mean()
            loss.backward()
            run.batch()
            optimizer.step()
