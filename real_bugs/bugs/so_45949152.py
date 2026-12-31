"""Tensorflow random values

library  TensorFlow 1, rebuilt in PyTorch
symptom  the accuracy does not converge and seems to get random values
kind     input scale
defect   the raw columns of the wine data, with values of up to 1,680, go into the network
fix      the mean of each column is subtracted, and the column is divided by the standard deviation
data     same, the wine data with 133 training rows
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = table("wine")
    if fixed:
        mean, deviation = x.mean(0), x.std(0)
        x, xv = (x - mean) / deviation, (xv - mean) / deviation
    y, yv = y + 1, yv + 1  # the file has the classes 1, 2 and 3, and the network has 4 outputs
    x, y = torch.tensor(x), torch.tensor(y).long()
    net = nn.Sequential(nn.Linear(13, 10), nn.ReLU(), nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 4))
    for layer, stddev, bias in ((net[0], 0.1, 0), (net[2], 0.1, 0), (net[4], 0.5, 1)):
        nn.init.normal_(layer.weight, std=stddev)
        nn.init.constant_(layer.bias, bias)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.5)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(14):
        for step in range(50):  # 700 steps in all, as in the post
            rows = torch.randperm(len(x))[:30]
            cross_entropy = F.cross_entropy(net(x[rows]), y[rows])
            optimizer.zero_grad()
            cross_entropy.backward()
            run.batch()
            optimizer.step()
