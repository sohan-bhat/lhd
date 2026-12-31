"""Input Derivative of a NN in the Loss function in PyTorch

library  PyTorch
symptom  the loss is not decreasing
kind     training loop
defect   the gradient with respect to the input has no graph, so the loss does not reach the weights
fix      torch.autograd.grad with create_graph=True
data     same, the 100 points of the post and the gradient of a quadratic function
"""
from realbugs.kit import *


def slope(model, x):
    """The gradient of the output with respect to the input, which keeps the graph to the weights."""
    x = x.clone().requires_grad_()
    V = model(x)
    return torch.autograd.grad(V, x, torch.ones_like(V), create_graph=True)[0]


def program(fixed, run):
    model = nn.Sequential(
        nn.Linear(2, 10), nn.ReLU(),
        nn.Linear(10, 10), nn.ReLU(),
        nn.Linear(10, 1),
    )
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    P = torch.tensor([[20.1892, -26.6218], [-26.6218, 38.0375]])
    side = torch.linspace(-3, 3, 10)
    x = torch.cartesian_prod(side, side)
    xv = torch.rand(500, 2, generator=torch.Generator().manual_seed(0)) * 6 - 3
    S, Sv = 2 * x @ P, 2 * xv @ P

    def score():
        with torch.enable_grad():
            return minus_error(slope(model, xv).detach(), Sv)

    run.watch(model, xv, score)
    for epoch in run.epochs(15):  # 999 steps in the post
        for _ in range(66):
            if fixed:
                grad_V = slope(model, x)
            else:
                grad_V = torch.autograd.functional.jacobian(model, x).requires_grad_()
            loss = loss_fn(grad_V, S)
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
