"""Weak optimizers in Pytorch

library  PyTorch
symptom  very slow convergence, and no arbitrarily small loss in 20,000 steps
kind     training loop
defect   zero_grad is called only once before the loop, so every step adds to all older gradients
fix      zero_grad before every backward pass, and a loss over all 1,000 rows as in the code of the answer
data     same, 1,000 random numbers, with the Adam optimizer of the post and 3,000 steps
"""
from realbugs.kit import *


class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.f1 = nn.Linear(1, 1)

    def forward(self, x):
        return self.f1(x)


def program(fixed, run):
    rng = torch.Generator().manual_seed(0)
    X, Xv = torch.randn(1000, 1, 1, generator=rng), torch.randn(500, 1, 1, generator=rng)
    net = SimpleNet()
    optimizer = torch.optim.Adam(params=net.parameters())
    run.watch(net, Xv, lambda: minus_error(output(net, Xv), Xv))
    optimizer.zero_grad()
    for epoch in run.epochs(15):
        for step in range(200):
            x = X if fixed else X[0]  # the loop over batches in the post takes only the first row
            if fixed:
                optimizer.zero_grad()
            loss = torch.mean((net(x) - x) ** 2)
            loss.backward()
            run.batch()
            optimizer.step()
