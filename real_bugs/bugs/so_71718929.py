"""Output of the model depends on the shape of the weights tensor

library  PyTorch
symptom  the error stays at about 0.5, although the network only has to add three numbers
kind     loss
defect   outputs of shape (1024, 1) and targets of shape (1024) give a loss over 1024 x 1024 pairs
fix      targets of shape (1024, 1)
data     same, 1,024 rows of three random numbers with the sum of each row as the target
"""
from realbugs.kit import *


def program(fixed, run):
    rng = np.random.default_rng(0)
    X, xv = (torch.tensor(rng.random((rows, 3))).float() for rows in (1024, 256))
    y, yv = X.sum(dim=1), xv.sum(dim=1)
    if fixed:
        y = y.unsqueeze(-1)
    m = nn.Sequential(nn.Linear(3, 1, bias=False))
    m[0].weight = nn.Parameter(torch.zeros(1, 3))
    optim = torch.optim.SGD(m.parameters(), lr=10e-2)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, "min", factor=0.5, patience=20)
    mse = nn.MSELoss()
    run.watch(m, xv, lambda: minus_error(output(m, xv), yv))
    for epoch in run.epochs(20):
        for step in range(25):
            optim.zero_grad()
            loss = mse(m(X), y)
            loss.backward()
            run.batch()
            optim.step()
            scheduler.step(loss)
