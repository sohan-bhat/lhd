"""XOR neural network does not learn

library  PyTorch
symptom  training accuracy stays at 50 percent
kind     hidden activation
defect   no activation between the two linear layers
fix      a relu after the first layer
data     same, the XOR generator of the post
"""
from realbugs.kit import *


class MyModel(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fc1 = nn.Linear(2, 2)
        self.fc2 = nn.Linear(2, 1)
        self.fixed = fixed

    def forward(self, out):
        out = F.relu(self.fc1(out)) if self.fixed else self.fc1(out)
        return torch.sigmoid(self.fc2(out))


def xor(rng, rows):
    x = rng.integers(0, 2, size=(rows, 2)).astype(np.float32)
    return x, (x[:, 0] != x[:, 1]).astype(np.float32)


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = xor(rng, 1000), xor(rng, 100)
    net = MyModel(fixed)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
    run.watch(net, xv, lambda: binary_accuracy(output(net, xv), yv))
    for epoch in run.epochs(20):
        for _ in range(2):  # 40 epochs, as in the post
            for xb, yb in minibatches(x, y, 10):
                optimizer.zero_grad()
                loss = F.binary_cross_entropy(net(xb), yb[:, None])
                loss.backward()
                run.batch()
                optimizer.step()
