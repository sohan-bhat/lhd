"""Super high cost Tensorflow

library  TensorFlow 1, rebuilt in PyTorch
symptom  the cost falls to 3,256,106,752 and stays there, and the predictions are far from the prices
kind     input scale
defect   raw areas and prices, all rows in one batch, and large start weights
fix      inputs and prices standardized, batches of 50, start weights with a deviation of 0.005, and a mean cost
data     stand-in, 1,000 generated houses with the 5 columns of the post, and 3,000 steps in both versions
"""
from realbugs.kit import *


def houses(count):
    """Quality, living area, places in the garage, basement area, bathrooms, and the price in dollars."""
    rng = np.random.default_rng(0)
    quality = np.rint(rng.normal(6.1, 1.4, count)).clip(1, 10)
    size = quality - 6.1
    area = np.exp(7.25 + 0.12 * size + rng.normal(0, 0.27, count))
    garage = np.rint(1.77 + 0.3 * size + rng.normal(0, 0.6, count)).clip(0, 4)
    basement = (1057 + 150 * size + rng.normal(0, 370, count)).clip(0)
    baths = np.rint(1.57 + 0.2 * size + rng.normal(0, 0.45, count)).clip(0, 3)
    price = 180000 + 27000 * size + 50 * (area - 1515) + 14000 * (garage - 1.77) + 30 * (basement - 1057)
    price = (price + rng.normal(0, 25000, count)).clip(35000)
    return np.stack([quality, area, garage, basement, baths], axis=1).astype(int), price.astype(int)[:, None]


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.l1, self.pred = nn.Linear(5, 3), nn.Linear(3, 1)
        for layer in (self.l1, self.pred):
            nn.init.normal_(layer.weight, std=0.005 if fixed else 0.1)
            nn.init.constant_(layer.bias, 0 if fixed else 0.1)

    def forward(self, x):
        return self.pred(F.relu(self.l1(x)))


def program(fixed, run):
    x, y = houses(1450)
    x, xv, y, yv = x[:1000], x[1000:], y[:1000], y[1000:]
    middle, width = (y.mean(), y.std()) if fixed else (0, 1)
    if fixed:
        x, xv = (x - x.mean(axis=0)) / x.std(axis=0), (xv - x.mean(axis=0)) / x.std(axis=0)
        y = (y - middle) / width
    x, y, xv = x.astype(np.float32), y.astype(np.float32), xv.astype(np.float32)
    batch_size = 50 if fixed else 1000
    model = Net(fixed)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    run.watch(model, xv, lambda: minus_error(output(model, xv) * width + middle, yv))
    for epoch in run.epochs(15):
        for _ in range(200 * batch_size // 1000):
            for xb, yb in minibatches(x, y, batch_size, shuffle=False):
                optimizer.zero_grad()
                errors = (model(xb) - yb) ** 2
                cost = errors.mean() if fixed else errors.sum() / (2 * 1000)
                cost.backward()
                run.batch()
                optimizer.step()
