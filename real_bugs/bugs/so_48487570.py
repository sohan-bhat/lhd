"""Low accuracy in neural network with Tensorflow

library  TensorFlow 1, rebuilt in PyTorch
symptom  the accuracy is about 0.1 and never more than 0.2, and the cross entropy does not go below 230
kind     input scale
defect   raw pixels from 0 to 255 go into the network
fix      the pixels are divided by 255
data     same, CIFAR-10 with 10,000 training rows, and 10 passes instead of 1
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("cifar10", 10000, 1000)
    x, xv = [a.reshape(-1, 3072).astype(np.float32) for a in (x, xv)]
    if fixed:
        x, xv = x / 255, xv / 255
    sizes = [3072, 200, 100, 60, 30, 10]
    parts = []
    for inputs, units in zip(sizes, sizes[1:]):
        layer = nn.Linear(inputs, units)
        nn.init.trunc_normal_(layer.weight, std=0.1, a=-0.2, b=0.2)
        nn.init.constant_(layer.bias, 1 if units == 10 else 0.1)
        parts += [layer, nn.ReLU()]
    net = nn.Sequential(*parts[:-1])
    optimizer = torch.optim.Adam(net.parameters(), lr=0.003)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(x, y.reshape(-1), 100, shuffle=False):
            cross_entropy = F.cross_entropy(net(xb), yb) * 100
            optimizer.zero_grad()
            cross_entropy.backward()
            run.batch()
            optimizer.step()
