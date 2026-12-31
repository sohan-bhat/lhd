"""My DNN return the same prediction for all test data (tensorflow)

library  TensorFlow 1, rebuilt in PyTorch
symptom  every test row gets the same prediction after 10,000 steps
kind     labels
defect   the four target columns keep raw units
fix      the target columns are normalized, here to mean 0 and deviation 1
data     stand-in, 600 rows of 54 predictors between 0 and 1 and four targets between 5,000 and 40,000
"""
from realbugs.kit import *


def samples():
    rng = np.random.default_rng(0)
    size = rng.uniform(-1, 1, (800, 1))
    x = 0.5 + 0.45 * size * rng.choice([-1, 1], 54) + rng.normal(0, 0.05, (800, 54))
    y = np.array([12000, 18000, 24000, 30000]) + size * np.array([6000, -8000, 5000, 9000])
    return split(x.clip(0, 1), y + rng.normal(0, 800, (800, 4)))


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_1 = nn.Linear(54, 4, bias=False)
        self.w_2 = nn.Linear(4, 4, bias=False)
        nn.init.uniform_(self.w_1.weight, -2, 2)
        nn.init.uniform_(self.w_2.weight, -2, 2)

    def forward(self, x):
        return self.w_2(torch.sigmoid(self.w_1(x) + 1))


def program(fixed, run):
    (x, y), (xv, yv) = samples()
    mean, deviation = (y.mean(axis=0), y.std(axis=0)) if fixed else (0, 1)
    x, y = torch.tensor(x), torch.tensor((y - mean) / deviation)
    model = Network()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    run.watch(model, xv, lambda: minus_error(output(model, xv) * deviation + mean, yv))
    for epoch in run.epochs(20):
        for step in range(500):
            optimizer.zero_grad()
            cost = ((model(x) - y) ** 2).sum() / (2 * len(x))
            cost.backward()
            run.batch()
            optimizer.step()
