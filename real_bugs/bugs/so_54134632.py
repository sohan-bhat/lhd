"""Why doesn't tf.train.GradientOptimizer work on my digit recognition model, while ShampooOptimizer from tensorflow.contrib works just fine?

library  TensorFlow 1, rebuilt in PyTorch
symptom  the accuracy stays around 11 percent, and all 87 hidden units have the same weights
kind     start weights
defect   all weights start at one, so all hidden units calculate and learn the same
fix      random start weights from minus 0.1 to 0.1
data     same, raw MNIST with 10,000 rows, a quarter of the rows in each of the 300 steps, and no early stop
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv, y = torch.tensor(x.reshape(-1, 784)).float(), xv.reshape(-1, 784), torch.tensor(y).long()
    net = nn.Sequential(nn.Linear(784, 87), nn.ReLU(), nn.Linear(87, 10))
    for name, p in net.named_parameters():
        if fixed and "weight" in name:
            nn.init.uniform_(p, -0.1, 0.1)
        else:
            nn.init.ones_(p)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.001)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(15):
        for step in range(20):
            rows = torch.randperm(len(x))[:2500]
            optimizer.zero_grad()
            loss = F.cross_entropy(net(x[rows]), y[rows])
            loss.backward()
            run.batch()
            optimizer.step()
