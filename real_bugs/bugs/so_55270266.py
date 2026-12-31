"""pytorch linear regression given wrong results

library  PyTorch
symptom  the weight ends at 1.74 and the bias at 0.18, where 6 and 5 are right
kind     loss
defect   outputs of shape (100, 1) and targets of shape (100) give a loss over 100 x 100 pairs in 100 epochs
fix      targets of shape (100, 1) and 10,000 epochs
data     same, the generator of the post with 100 points
"""
from realbugs.kit import *


class LinearRegressionPytorch(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, x):
        return self.linear(x.view(x.size(0), -1))


def points(rng):
    x = rng.uniform(0, 10, 100)
    y = 6 * x + 5 + rng.normal(0, 5, 100)
    return torch.tensor(x).float(), torch.tensor(y).float()


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = points(rng), points(rng)
    if fixed:
        y = y.view(-1, 1)
    model = LinearRegressionPytorch()
    criterium = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.00001)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(20):
        for _ in range(500 if fixed else 5):  # 10,000 epochs with the fix and 100 epochs in the post
            loss = criterium(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
