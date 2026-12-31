"""Why is TensorFlow predicting all 0's or all 1's after training?

library  TensorFlow before 1.0, rebuilt in PyTorch
symptom  the network predicts class 0 for every row, and the weights are nan
kind     loss
defect   the log of a softmax output of exactly 0 gives an infinite loss and then nan
fix      softmax_cross_entropy_with_logits on the values before the softmax
data     stand-in, 3,000 generated credit customers with the raw columns of the post, one row per step
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.linear = nn.Linear(10, 2)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x):
        values = self.linear(x)
        return values if self.fixed else torch.softmax(values, dim=1)


def customers(count):
    """Used credit, age, three counts of late payments, debt ratio, income, loans, houses and dependents."""
    rng = np.random.default_rng(0)
    used, age = rng.beta(0.6, 1.2, count), rng.normal(52, 15, count).clip(21, 95).round()
    late = rng.poisson(np.outer(0.3 * used, [1, 0.4, 0.4]))
    income = rng.lognormal(8.6, 0.6, count).round()
    debt = rng.lognormal(-1.2, 0.8, count)
    income[rng.random(count) < 0.2] = 0  # a missing income is 0, and the debt is then in dollars
    debt[income == 0] = rng.integers(0, 6000, (income == 0).sum())
    loans, houses, family = rng.poisson(8, count), rng.poisson(1, count), rng.poisson(0.7, count)
    risk = 3 * used + 1.2 * late.sum(axis=1) - 0.03 * age + rng.logistic(0, 0.6, count)
    x = np.stack([used, age, late[:, 0], debt, income, loans, late[:, 1], houses, late[:, 2], family], axis=1)
    return x.astype(np.float32), (risk > np.quantile(risk, 0.93)).astype(int)


def program(fixed, run):
    x, y = customers(4000)
    x, y, xv, yv = torch.tensor(x[:3000]), torch.tensor(one_hot(y[:3000], 2)), x[3000:], y[3000:]
    model = Net(fixed)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for g in range(200 * epoch - 200, 200 * epoch):
            optimizer.zero_grad()
            out, y_ = model(x[g:g + 1]), y[g:g + 1]
            cross_entropy = softmax_loss(out, y_).sum() if fixed else -(y_ * torch.log(out)).sum()
            cross_entropy.backward()
            run.batch()
            optimizer.step()
