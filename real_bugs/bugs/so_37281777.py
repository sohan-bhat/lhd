"""Tensorflow on simple linear regression

library  TensorFlow before 1.0, rebuilt in PyTorch
symptom  the loss stops at 2.18366, although the targets from 0 to 6 have no noise
kind     loss
defect   outputs of the shape 1000x1 minus targets of the shape 1000 give a matrix of 1000x1000 errors
fix      the outputs are squeezed to the shape 1000 before the difference
data     same, the generator of the post with 1,000 rows, with 2,250 steps instead of 10,000
"""
from realbugs.kit import *


def rows(rng):
    xx = rng.integers(0, 1000, (1000, 3)) / 1000
    return torch.tensor(xx).float(), torch.tensor(xx @ np.array([2, 1.4, 3])).float()


def program(fixed, run):
    rng = np.random.default_rng(0)
    (xx, yy), (xv, yv) = rows(rng), rows(rng)
    model = nn.Linear(3, 1, bias=False)
    nn.init.trunc_normal_(model.weight, std=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(150):
            optimizer.zero_grad()
            y = model(xx)
            cost = ((y.squeeze() if fixed else y) - yy).square().mean()
            cost.backward()
            run.batch()
            optimizer.step()
