"""tensorflow mnist neural network model low accuracy

library  TensorFlow 1, rebuilt in PyTorch
symptom  accuracy is 0.098 after 10,000 steps
kind     input scale
defect   the log of a softmax is numerically unstable with raw pixels from 0 to 255
fix      the images are divided by 255
data     same, 10,000 rows of MNIST
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 2000)
    scale = 255 if fixed else 1
    x, xv = [torch.tensor(a.reshape(-1, 784) / scale).float() for a in (x, xv)]
    y = torch.tensor(one_hot(y, 10))
    net = nn.Sequential(nn.Linear(784, 10), nn.Softmax(dim=1))
    for p in net.parameters():
        nn.init.zeros_(p)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.05)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(15):
        for step in range(200):
            rows = torch.randint(len(x), (100,))
            optimizer.zero_grad()
            loss = -(y[rows] * torch.log(net(x[rows]))).sum(1).mean()
            loss.backward()
            run.batch()
            optimizer.step()
