"""Pytorch model doesn't learn identity function?

library  PyTorch
symptom  the loss moves between 0.65 and 0.73 for 50,000 steps
kind     training loop
defect   optimizer.step() is missing, a softmax comes before CrossEntropyLoss, and dropout is 0.5
fix      the step is added, and the softmax and the dropout are removed
data     same, the four rows of the post
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.input = nn.Linear(2, 4)
        self.hidden = nn.Linear(4, 4)
        self.output = nn.Linear(4, 2)
        self.relu = nn.ReLU()
        self.softmax = nn.Identity() if fixed else nn.Softmax(dim=1)
        self.dropout = nn.Dropout(0.0 if fixed else 0.5)

    def forward(self, x):
        x = self.relu(self.dropout(self.input(x)))
        x = self.relu(self.dropout(self.hidden(x)))
        return self.softmax(self.output(x))


def program(fixed, run):
    x = torch.tensor([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=torch.float)
    y = x.argmax(dim=1)
    net = Net(fixed)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    run.watch(net, x, lambda: accuracy(output(net, x), y))
    for epoch in run.epochs(15):
        for step in range(100):
            optimizer.zero_grad()
            loss = F.cross_entropy(net(x), y)
            loss.backward()
            run.batch()
            if fixed:
                optimizer.step()
