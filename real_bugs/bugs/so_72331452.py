"""Why mini-batches larger than 1 doesn't work, but larger accumulating gradients work?

library  PyTorch
symptom  the loss stays at 0.25 for 25,000 steps, and with single rows the loss falls to 0.002
kind     loss
defect   outputs of shape (4, 1) and labels of shape (4) give a loss over all pairs of rows
fix      labels[:, None], so the labels have the shape (4, 1)
data     same, random rows of XOR in batches of 4
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(2, 3, True)
        self.fc1 = nn.Linear(3, 1, True)

    def forward(self, x):
        x = torch.sigmoid(self.fc(x))
        return self.fc1(x)


def data(n):
    inputs = np.random.randint(0, 2, (n, 2))
    outputs = np.logical_xor(inputs[:, 0], inputs[:, 1])
    return torch.tensor(inputs, dtype=torch.float32), torch.tensor(outputs, dtype=torch.float32)


def program(fixed, run):
    net = Net()
    test, truth = torch.tensor([[0., 0], [0, 1], [1, 0], [1, 1]]), np.array([0, 1, 1, 0])
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01)
    run.watch(net, test, lambda: minus_error(output(net, test), truth))
    for epoch in run.epochs(20):
        for _ in range(1250):
            input, labels = data(4)
            optimizer.zero_grad()
            outputs = net(input)
            loss = (outputs - (labels[:, None] if fixed else labels)).pow(2).mean()
            loss.backward()
            run.batch()
            optimizer.step()
