"""Extremely low accuracy for IRIS dataset using CNN

library  PyTorch
symptom  the accuracy is around 40 to 50 percent and changes with every execution
kind     last activation
defect   NLLLoss gets the raw output of the last layer and one minus this output, which are no probabilities
fix      a sigmoid on the output of the last layer
data     same, the classes setosa and versicolor of the iris table
"""
from itertools import chain, islice

from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 6, kernel_size=1)
        self.conv2 = nn.Conv1d(6, 16, kernel_size=1)
        self.dropout = nn.Dropout2d()
        self.fc1 = nn.Linear(64, 16)
        self.fc2 = nn.Linear(16, 1)
        self.fixed = fixed

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.dropout(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        if self.fixed:
            x = torch.sigmoid(x)
        return torch.cat((x, 1 - x), -1)


def program(fixed, run):
    (x, y), (xv, yv) = table("iris", 0.1)
    mean, std = x.mean(0), x.std(0)
    x, xv = [((a - mean) / std)[b < 2][:, None] for a, b in ((x, y), (xv, yv))]
    y, yv = y[y < 2], yv[yv < 2]
    model = Net(fixed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    batches = chain.from_iterable(minibatches(x, y, 1) for _ in range(2))
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):  # the two epochs of the post in ten equal parts
        for xb, yb in islice(batches, len(x) // 5):
            optimizer.zero_grad()
            loss = F.nll_loss(model(xb), yb)
            loss.backward()
            run.batch()
            optimizer.step()
