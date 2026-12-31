"""Why is a simple Binary classification failing in a feedforward neural network?

library  PyTorch
symptom  the predictions for the training data are much worse than expected
kind     training loop
defect   100 training steps on one batch before the next batch, and only one loop over the batches
fix      100 epochs over all batches with shuffled samples and one optimizer
data     stand-in, 5,760 rows of 40 scaled columns, with most planets in the first rows of the table
"""
from realbugs.kit import *


class KOIClassifier(nn.Module):
    def __init__(self, input_dim, out_dim):
        super().__init__()
        self.linear1 = nn.Linear(input_dim, 32)
        self.linear2 = nn.Linear(32, 32)
        self.linear3 = nn.Linear(32, out_dim)

    def forward(self, xb):
        out = F.relu(self.linear1(xb))
        out = F.relu(self.linear2(out))
        return torch.sigmoid(self.linear3(out))


def kepler(count):
    """Rows in the order of the table, where the share of planets falls from 62 to 0 percent."""
    rng = np.random.default_rng(0)
    y = rng.random(count) < np.linspace(0.62, 0, count)
    x = rng.normal(0, 0.22, (2, 40))[y.astype(int)] + rng.normal(size=(count, 40))
    return x.astype(np.float32), y.astype(np.float32).reshape(-1, 1)


def program(fixed, run):
    x, y = kepler(7200)
    test = np.arange(7200) % 5 == 4
    (x, y), (xv, yv) = (x[~test], y[~test]), (x[test], y[test])
    model = KOIClassifier(40, 1)
    criterion = nn.BCELoss()
    optim = torch.optim.SGD(model.parameters(), lr=0.001)
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        if fixed:
            steps = [batch for _ in range(10) for batch in minibatches(x, y, 64)]
        else:  # 9 of the 90 batches
            # A new SGD without momentum for every batch is the same as one optimizer.
            part = slice(576 * epoch - 576, 576 * epoch)
            steps = [batch for batch in minibatches(x[part], y[part], 64, shuffle=False) for _ in range(100)]
        for xb, yb in steps:
            loss = criterion(model(xb), yb)
            optim.zero_grad()
            loss.backward()
            run.batch()
            optim.step()
