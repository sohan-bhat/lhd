"""SGD converges but batch learning does not, simple regression in tensorflow

library  TensorFlow 1, rebuilt in PyTorch
symptom  with all rows in every step, the result is only the mean of the targets
kind     loss
defect   targets of shape (50) minus outputs of shape (50, 1) give the differences of all 2,500 pairs
fix      targets of shape (50, 1)
data     same, the 50 rows and the 200 steps of the post, and 50 more rows of the same formula for the score
"""
from realbugs.kit import *


def rows(first):
    s = np.stack([first, 11 - first], 1)
    return torch.tensor(s).float(), torch.tensor(s @ [1, 4] + 2).float()


def program(fixed, run):
    (s, y), (sv, yv) = rows(np.linspace(1, 10, 50)), rows(np.random.default_rng(0).uniform(1, 10, 50))
    if fixed:
        y = y.reshape(-1, 1)
    model = nn.Linear(2, 1)
    nn.init.trunc_normal_(model.weight, std=0.1, a=-0.2, b=0.2)
    nn.init.zeros_(model.bias)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    run.watch(model, sv, lambda: minus_error(output(model, sv), yv))
    for epoch in run.epochs(10):
        for _ in range(20):
            loss = (y - model(s)).pow(2).mean()
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
