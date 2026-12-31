"""Why deep NN can't approximate simple ln(x) function?

library  TensorFlow 1, rebuilt in PyTorch
symptom  the network only learns to guess -1.00 for every input
kind     start weights
defect   start weights and biases from a uniform range of 0 to 1, with plain gradient descent at 0.01
fix      start weights from a truncated normal of 0.1, biases of 0.1, and Adam at 0.0001 with batches of 500
data     same, random inputs from 0 to 1 with the log of each input
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.h1 = nn.Linear(1, 50)
        self.h2 = nn.Linear(50, 10)
        self.out = nn.Linear(10, 1)
        for layer in self.children():
            if fixed:
                nn.init.trunc_normal_(layer.weight, std=0.1, a=-0.2, b=0.2)
                nn.init.constant_(layer.bias, 0.1)
            else:
                nn.init.uniform_(layer.weight)
                nn.init.uniform_(layer.bias)

    def forward(self, x):
        return self.out(torch.relu(self.h2(torch.relu(self.h1(x)))))


def program(fixed, run):
    xv = np.random.default_rng(0).random((1000, 1)).astype(np.float32)
    yv = np.log(xv)
    net = Net(fixed)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-4) if fixed else torch.optim.SGD(net.parameters(), lr=0.01)
    run.watch(net, xv, lambda: minus_error(output(net, xv), yv))
    for epoch in run.epochs(20):
        for step in range(500):
            x = torch.tensor(np.random.rand(500 if fixed else 50, 1)).float()
            optimizer.zero_grad()
            loss = F.mse_loss(net(x), torch.log(x))
            loss.backward()
            run.batch()
            optimizer.step()
