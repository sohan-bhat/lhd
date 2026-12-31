"""Why do I get different weights when using TensorFlow for multiple linear regression?

library  TensorFlow 1, rebuilt in PyTorch
symptom  the weights end at -0.481, 1.403 and 0.701, where 0.4, 0.9 and 1 are right
kind     loss
defect   targets of shape (100) and outputs of shape (100, 1) give a loss over 100 x 100 pairs
fix      targets of shape (100, 1)
data     same, the 100 rows of the post
"""
from realbugs.kit import *


def rows(i):
    x = np.column_stack([i, i + 10, np.ones(len(i))])
    return torch.tensor(x).float(), torch.tensor(x @ [0.4, 0.9, 1]).float()


def program(fixed, run):
    (x, y), (xv, yv) = rows(np.arange(100)), rows(np.arange(100) + 0.5)
    if fixed:
        y = y.view(-1, 1)
    model = nn.Linear(3, 1, bias=False)
    nn.init.normal_(model.weight)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.000001)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(20):
        for iteration in range(250):
            optimizer.zero_grad()
            loss = ((y - model(x)) ** 2).mean()
            loss.backward()
            run.batch()
            optimizer.step()
