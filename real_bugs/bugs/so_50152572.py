"""Tensorflow: my Iris classifier (without estimators) is not working

library  TensorFlow 1, rebuilt in PyTorch
symptom  the accuracy hovers around 0.33 for 400 steps
kind     labels
defect   two calls of sess.run move the iterator twice, so the labels come from another batch than the inputs
fix      the inputs and the labels come from one call
data     same, the iris table with 120 training rows
"""
from realbugs.kit import *


def batches(count, size=32):
    """The endless row numbers of shuffle(200).repeat().batch(32)."""
    rows = torch.randperm(count)
    while True:
        while len(rows) < size:
            rows = torch.cat([rows, torch.randperm(count)])
        yield rows[:size]
        rows = rows[size:]


def program(fixed, run):
    (x, y), (xv, yv) = table("iris", 0.2)
    x, y = torch.tensor(x), torch.tensor(y).long()
    net = nn.Sequential(nn.Linear(4, 10), nn.ReLU(), nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 10), nn.ReLU(),
                        nn.Linear(10, 3), nn.Softmax(dim=1))
    for layer in net[::2]:
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    data = batches(len(x))
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(10):
        for n in range(39):
            rows = next(data)
            labels = y[rows if fixed else next(data)]
            loss = F.cross_entropy(net(x[rows]), labels)
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
