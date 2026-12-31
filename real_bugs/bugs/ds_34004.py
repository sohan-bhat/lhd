"""My Neural network in Tensorflow does a bad job in comparison to the same Neural network in Keras

library  TensorFlow 1, rebuilt in PyTorch
symptom  R squared is far below zero, and the Keras program reaches 0.86
kind     learning rate
defect   a learning rate of 0.0001 in place of 0.001, other start weights and no dropout
fix      a learning rate of 0.001, uniform start weights and dropout of 0.1, as in the Keras program
data     stand-in, 10,000 generated rows like the Rossmann sales, with a scaled distance and 1,005 steps
"""
from realbugs.kit import *


def shop_days(count):
    """One-hot columns, the scaled distance to the next competitor, and the sales of one day, which are 0 for a closed shop."""
    rng = np.random.default_rng(0)
    day, month, state = rng.integers(0, 7, count), rng.integers(0, 12, count), rng.choice(4, count, p=(0.97, 0.01, 0.01, 0.01))
    store, assortment = rng.choice(4, count, p=(0.54, 0.31, 0.13, 0.02)), rng.choice(3, count, p=(0.53, 0.46, 0.01))
    opened = rng.random(count) < np.where(day == 6, 0.03, 0.97)
    promo, school = (day < 5) & (rng.random(count) < 0.5), rng.random(count) < 0.18
    distance = rng.lognormal(7.75, 1.2, count)
    level = 8.7 + 0.33 * promo + 0.04 * school + np.array([0.2, 0.05, 0, 0, 0.05, 0, 0.1])[day] + 0.1 * assortment
    level += np.where(store == 3, 0.4, 0) + np.where(month == 11, 0.25, 0) - 0.05 * (np.log(distance) - 7.75)
    sales = opened * np.exp(level + rng.normal(size=count) * 0.15)
    parts = [one_hot(day, 7), opened[:, None], one_hot(promo, 2), one_hot(state, 4), one_hot(school, 2), one_hot(store, 4),
             one_hot(assortment, 3), ((distance - distance.mean()) / distance.std())[:, None], one_hot(month, 12),
             one_hot(month // 3, 4)]
    return np.concatenate(parts, axis=1), sales[:, None]


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.hidden = nn.ModuleList([nn.Linear(40, 64), nn.Linear(64, 64), nn.Linear(64, 64), nn.Linear(64, 64)])
        self.logits = nn.Linear(64, 1)
        self.dropout = nn.Dropout(0.1 if fixed else 0.0)
        for layer in (*self.hidden, self.logits):
            nn.init.zeros_(layer.bias)
            if fixed:
                nn.init.uniform_(layer.weight, -0.05, 0.05)
            else:
                nn.init.xavier_uniform_(layer.weight)

    def forward(self, x):
        for layer in self.hidden:
            x = self.dropout(torch.relu(layer(x)))
        return self.logits(x)


def program(fixed, run):
    (x, y), (xv, yv) = split(*shop_days(12500), 0.2)
    model = Net(fixed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001 if fixed else 0.0001)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(67):
            for xb, yb in minibatches(x, y, 10000):
                optimizer.zero_grad()
                loss = F.mse_loss(model(xb), yb)
                loss.backward()
                run.batch()
                optimizer.step()
