"""PyTorch network produces constant output

library  PyTorch
symptom  every test point gets exactly the same output value, and later the output is inf
kind     other
defect   the gradients explode, because the size of the gradient has no limit
fix      clip_grad_norm with a largest norm of 0.1
data     stand-in, 600 generated rows with three inputs from minus 100 to 100 and the target a plus b minus c
"""
from realbugs.kit import *


class FeedForwardNet(nn.Module):
    def __init__(self, l1_size, l2_size):
        super().__init__()
        self.fc1 = nn.Linear(3, l1_size)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(l1_size, l2_size)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(l2_size, 1)

    def forward(self, x):
        out = self.relu1(self.fc1(x))
        out = self.relu2(self.fc2(out))
        return self.fc3(out)


def points(rng, count):
    x = rng.uniform(-100, 100, (count, 3))
    return torch.tensor(x).float(), torch.tensor(x @ np.array([[1], [1], [-1]])).float()


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = points(rng, 600), points(rng, 300)
    model = FeedForwardNet(5, 3)
    optimizer = torch.optim.SGD(model.parameters(), 0.001, momentum=0.9)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(11):
        for i in range(len(x)):
            optimizer.zero_grad()
            loss = (y[i:i + 1] - model(x[i:i + 1])).pow(2).sum()
            loss.backward()
            run.batch()
            if fixed:
                nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            optimizer.step()
