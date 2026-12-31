"""Loss is Nan - PyTorch

library  PyTorch
symptom  the loss is nan with a learning rate of 1
kind     hidden activation
defect   no activation function between the two linear layers
fix      a ReLU after the first linear layer
data     same, MNIST with pixels from 0 to 1 and 10,000 training rows
"""
from realbugs.kit import *


class ModifiedNet(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.linear = nn.Linear(784, 1000)
        self.activation = nn.ReLU() if fixed else nn.Identity()
        self.linear2 = nn.Linear(1000, 10)

    def forward(self, x):
        return self.linear2(self.activation(self.linear(x.view(-1, 784))))


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = (x / 255).astype(np.float32), (xv / 255).astype(np.float32)
    net = ModifiedNet(fixed)
    optimizer = torch.optim.SGD(net.parameters(), lr=1)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(x, y, 64):
            optimizer.zero_grad()
            loss = F.cross_entropy(net(xb), yb)
            loss.backward()
            run.batch()
            optimizer.step()
