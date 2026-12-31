"""The loss value does not decrease

library  PyTorch
symptom  the loss does not decrease
kind     training loop
defect   the gradient with respect to the input has no graph, so the loss does not reach the weights
fix      create_graph=True in torch.autograd.grad
data     stand-in, 1,000 points and the same points after one time step of 0.1 in a slow rotation
"""
from realbugs.kit import *


class Neural_Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(2, 300)
        self.nl = nn.Tanh()
        self.l2 = nn.Linear(300, 1)

    def forward(self, X):
        return self.l2(self.nl(self.l1(X)))


def euler(net, X, create_graph=False):
    """One step of forward Euler along the Hamiltonian field of the network."""
    gradH = torch.autograd.grad(torch.mean(net(X)), X, create_graph=create_graph)[0]
    return X + 0.1 * torch.stack([gradH[:, 1], -gradH[:, 0]], 1)


def points(seed):
    # the mean over 1,000 points divides the field of the network by 1,000, so the rotation is slow
    X = torch.rand(1000, 2, generator=torch.Generator().manual_seed(seed))
    return X.clone().requires_grad_(), X + 0.1 * 0.001 * torch.stack([X[:, 1], -X[:, 0]], 1)


def program(fixed, run):
    (X, y), (Xv, yv) = points(0), points(1)
    net = Neural_Network()
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-5)

    def score():
        with torch.enable_grad():
            return minus_error(1e4 * euler(net, Xv).detach(), 1e4 * yv)

    run.watch(net, Xv, score)
    for epoch in run.epochs(20):  # 1,000 steps, as in the comment of the post
        for step in range(50):
            loss = F.mse_loss(euler(net, X, create_graph=fixed), y, reduction="sum")
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
