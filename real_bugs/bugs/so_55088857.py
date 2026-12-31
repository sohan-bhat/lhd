"""Tensorflow MNIST accuracy not calculated correctly

library  TensorFlow 1, rebuilt in PyTorch
symptom  accuracy is always 0.0, while the images of the MNIST helper give the right accuracy
kind     input scale
defect   the images hold raw pixels from 0 to 255
fix      the images are divided by 255
data     same, 10,000 rows of MNIST
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 2000)
    x, xv = [a.reshape(-1, 784).astype(np.float32) / (255 if fixed else 1) for a in (x, xv)]
    net = nn.Sequential(nn.Linear(784, 300), nn.ReLU(), nn.Linear(300, 100), nn.ReLU(), nn.Linear(100, 10))
    for p in net.parameters():
        nn.init.xavier_uniform_(p) if p.dim() > 1 else nn.init.zeros_(p)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(12):
        for xb, yb in minibatches(x, y, 50, shuffle=False):
            optimizer.zero_grad()
            loss = F.cross_entropy(net(xb), yb)
            loss.backward()
            run.batch()
            optimizer.step()
