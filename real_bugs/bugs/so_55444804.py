"""Pytorch Not Updating Variables in .step()

library  PyTorch
symptom  the loss is always the same, and w and b never change
kind     optimizer
defect   the optimizer gets an unused linear layer and not w and b, which also get no gradient
fix      the optimizer gets w and b, which now get a gradient
data     same, the three rows of the post, and two rows between these for the score
"""
from realbugs.kit import *


class Weights(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.w = nn.Parameter(torch.randn(2, 1), requires_grad=fixed)  # Variable() in the post drops the gradient
        self.b = nn.Parameter(torch.randn(1, 1), requires_grad=fixed)

    def forward(self, x):
        return x @ self.w + self.b


def program(fixed, run):
    x = torch.tensor([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]], requires_grad=True)
    y = torch.tensor([[2.0], [4.0], [6.0]])
    xv = torch.tensor([[1.5, 2.5], [2.5, 3.5]])
    yv = torch.tensor([[3.0], [5.0]])
    model = Weights(fixed)
    unused = nn.Linear(2, 1)
    optimizer = torch.optim.SGD([model.w, model.b] if fixed else unused.parameters(), lr=0.01)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(10):
        loss = F.mse_loss(model(x), y, reduction="sum")
        model.zero_grad()
        loss.backward()
        run.batch()
        optimizer.step()
