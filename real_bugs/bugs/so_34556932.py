"""XOR gate with a neural network

library  TensorFlow before 1.0, rebuilt in PyTorch
symptom  the network gets stuck when the relu is taken out
kind     hidden activation
defect   no relu after the hidden layer, so the whole network is linear and cannot learn XOR
fix      a relu after the hidden layer
data     same, the four rows of XOR, with 3,000 steps instead of 5,000
"""
from realbugs.kit import *


class Network(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.h1 = nn.Linear(2, 10)
        self.out = nn.Linear(10, 2)
        for p in self.parameters():
            nn.init.normal_(p)

    def forward(self, x):
        layer1 = self.h1(x)
        if self.fixed:
            layer1 = F.relu(layer1)
        return self.out(layer1)


def program(fixed, run):
    x = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]]).float()
    y = torch.tensor([0, 1, 1, 0])
    net = Network(fixed)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.2)
    run.watch(net, x, lambda: accuracy(output(net, x), y))
    for epoch in run.epochs(15):
        for _ in range(200):
            optimizer.zero_grad()
            loss = F.cross_entropy(net(x), y)
            loss.backward()
            run.batch()
            optimizer.step()
