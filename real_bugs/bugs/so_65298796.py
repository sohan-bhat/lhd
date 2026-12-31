"""Pytorch: No training effect after deepcopy

library  PyTorch
symptom  the accuracy and the weights of the copied network are exactly the same after the training
kind     optimizer
defect   the copied optimizer still holds the parameters of the old network
fix      a new optimizer with the parameters of the copied network
data     same, 10,000 images of MNIST, with 5 epochs before the copy and 10 recorded epochs after the copy
"""
from copy import deepcopy

from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 264)
        self.fc2 = nn.Linear(264, 10)

    def forward(self, x):
        x = F.relu(self.fc1(x.view(-1, 784)))
        x = F.relu(self.fc2(x))
        return F.log_softmax(x, dim=1)


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = (x / 255 - 0.1307) / 0.3081, (xv / 255 - 0.1307) / 0.3081

    def train(network, optimizer, epochs, after_backward):
        for epoch in epochs:
            for data, target in minibatches(x, y, 64):
                optimizer.zero_grad()
                loss = F.nll_loss(network(data), target)
                loss.backward()
                after_backward()
                optimizer.step()

    network = Net()
    optimizer = torch.optim.SGD(network.parameters(), lr=0.01, momentum=0.5)
    train(network, optimizer, range(5), lambda: None)

    network_cp = deepcopy(network)
    if fixed:
        optimizer_cp = torch.optim.SGD(network_cp.parameters(), lr=0.01, momentum=0.5)
    else:
        optimizer_cp = deepcopy(optimizer)
    run.watch(network_cp, xv, lambda: accuracy(output(network_cp, xv), yv))
    train(network_cp, optimizer_cp, run.epochs(10), run.batch)
