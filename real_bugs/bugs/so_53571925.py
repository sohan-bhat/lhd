"""tensorflow multi label classification mnist

library  TensorFlow 1, rebuilt in PyTorch
symptom  low accuracy on sequences of up to five digits
kind     optimizer
defect   plain gradient descent with a learning rate of 0.0001
fix      the Adam optimizer
data     same, 2,000 images of up to five MNIST digits side by side
scale    images of 14x70 in place of 28x140, and all filters and hidden units divided by 8
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 4, 3, padding=1)
        self.conv2 = nn.Conv2d(4, 8, 3, padding=1)
        self.conv3 = nn.Conv2d(8, 16, 3, padding=1)
        self.dense = nn.Linear(16 * 3 * 17, 128)
        self.heads = nn.ModuleList(nn.Linear(128, 11) for _ in range(5))
        for name, p in self.named_parameters():
            if p.dim() == 1:
                nn.init.constant_(p, 0 if name == "conv1.bias" else 1)
            else:
                std = 1.0 if name == "dense.weight" else 0.1
                nn.init.trunc_normal_(p, std=std, a=-2 * std, b=2 * std)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.relu(self.conv3(x)).flatten(1)
        x = F.relu(self.dense(x))
        return torch.stack([head(x) for head in self.heads], 1)


def sequences(rng, x, y, rows):
    """Images of 14x70 with 1 to 5 digits, where an empty place has the label 10."""
    pick = rng.integers(0, len(x), size=(rows, 5))
    empty = np.arange(5) >= rng.integers(1, 6, size=(rows, 1))
    digits = x[pick].reshape(rows, 5, 14, 2, 14, 2).mean((3, 5)) / 255
    labels = np.where(empty, 10, y[pick])
    digits[empty] = 0
    return digits.transpose(0, 2, 1, 3).reshape(rows, 1, 14, 70).astype(np.float32), labels


def program(fixed, run):
    train, test = images("mnist", 10000, 2000)
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = sequences(rng, *train, 2000), sequences(rng, *test, 500)
    net = Net()
    optimizer = (torch.optim.Adam if fixed else torch.optim.SGD)(net.parameters(), lr=0.0001)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(12):
        for _ in range(8):
            for xb, yb in minibatches(x, y, 32):
                optimizer.zero_grad()
                out = net(xb)
                loss = sum(F.cross_entropy(out[:, i], yb[:, i]) for i in range(5))
                loss.backward()
                run.batch()
                optimizer.step()
