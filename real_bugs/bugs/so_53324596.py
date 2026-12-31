"""Why does my MNIST dataset model only get an accuracy of around 11%?

library  TensorFlow 1, rebuilt in PyTorch
symptom  accuracy is about 11 percent, and the loss is 2.30 in all 1,000 steps
kind     start weights
defect   all five weight matrices start at zero
fix      start weights from a normal with a standard deviation of 1
data     same, MNIST with 10,000 training rows
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.w = nn.Linear(784, 700, bias=False)
        self.w2 = nn.Linear(700, 500, bias=False)
        self.w3 = nn.Linear(500, 500, bias=False)
        self.w4 = nn.Linear(500, 500, bias=False)
        self.w5 = nn.Linear(500, 10, bias=False)
        for weight in self.parameters():
            if fixed:
                nn.init.normal_(weight)
            else:
                nn.init.zeros_(weight)

    def forward(self, x):
        h1 = torch.tanh(self.w(x))
        h2 = torch.tanh(self.w2(h1))
        h3 = torch.tanh(self.w3(h2))
        h4 = torch.tanh(self.w4(h3))
        return self.w5(h4)


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 2000)
    x, xv = x.reshape(-1, 784) / 255, xv.reshape(-1, 784) / 255
    model = Net(fixed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(x, y, 100):
            optimizer.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            run.batch()
            optimizer.step()
