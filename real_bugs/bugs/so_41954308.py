"""Loss function works with reduce_mean but not reduce_sum

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss is NaN from epoch 1 on, while the mean gives 0.0517, 0.0314 and 0.0266
kind     loss
defect   the loss is the sum over 1,000 rows, so every update is 1,000 times larger than with the mean
fix      the mean over the rows
data     same, the generator of the post with 1,000 rows, and 250 more rows for the score
"""
from realbugs.kit import *


def program(fixed, run):
    x = np.random.default_rng(0).random((1250, 2))
    t = x[:, :1] ** 2 + np.sin(x[:, 1:])
    x, xv = torch.tensor(x).float().split((1000, 250))
    y, yv = torch.tensor(t).float().split((1000, 250))
    model = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1))
    for p in model.parameters():
        nn.init.normal_(p)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(100):
            optimizer.zero_grad()
            loss = F.mse_loss(model(x), y, reduction="mean" if fixed else "sum")
            loss.backward()
            run.batch()
            optimizer.step()
