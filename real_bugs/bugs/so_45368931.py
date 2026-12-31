"""cost function outputs 'nan' in tensorflow

library  TensorFlow 1, rebuilt in PyTorch
symptom  the cost is NaN
kind     last activation
defect   the cross-entropy takes the log of an output with no sigmoid, which can be negative
fix      a sigmoid on the output and a small number added inside the log
data     stand-in, 2,000 raw 20x20 images of planes and other objects from CIFAR-10, and 300 steps
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.conv = nn.Conv2d(3, 32, 4, padding="same", bias=False)
        self.out = nn.Linear(10 * 10 * 32, 1)
        nn.init.normal_(self.conv.weight, std=0.01)
        nn.init.xavier_uniform_(self.out.weight)
        nn.init.normal_(self.out.bias)

    def forward(self, x):
        h = F.max_pool2d(F.relu(self.conv(x)), 2)
        h = self.out(h.flatten(1))
        return torch.sigmoid(h) if self.fixed else h


def planes(x, y, first, second):
    """Raw 20x20 images of planes and of other objects in a random order."""
    rows = np.concatenate([np.flatnonzero(y[:, 0] == 0)[:first], np.flatnonzero(y[:, 0] > 0)[:second]])
    rows = np.random.default_rng(0).permutation(rows)
    return torch.tensor(x[rows, 6:26, 6:26]).float().permute(0, 3, 1, 2), torch.tensor(y[rows] == 0).float()


def program(fixed, run):
    train, held_out = images("cifar10", 6000, 4000)
    (x, y), (xv, yv) = planes(*train, 500, 1500), planes(*held_out, 300, 300)
    model = Net(fixed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    small = 1e-7 if fixed else 0
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for xb, yb in minibatches(x, y, 100, shuffle=False):  # the 20 steps of the post are one pass
            optimizer.zero_grad()
            p = model(xb)
            loss = -(yb * torch.log(p + small) + (1 - yb) * torch.log(1 - p + small)).mean()
            loss.backward()
            run.batch()
            optimizer.step()
