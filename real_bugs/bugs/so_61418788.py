"""Can neural networks handle redundant inputs?

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss is nan from the start when one of the four inputs is the same in every row
kind     input scale
defect   the scaling divides by the maximum minus the minimum of each input, which is 0 for the constant input
fix      the divisor is at least 0.000001
data     same, the generator of the post
"""
from scipy.optimize import minimize

from realbugs.kit import *


class NeuralNet(nn.Module):
    def __init__(self, sizes, lb, ub, fixed):
        super().__init__()
        self.lb = lb
        self.width = torch.clamp(ub - lb, min=1e-6) if fixed else ub - lb
        self.dense = nn.ModuleList([nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:])])
        for layer in self.dense:
            stddev = math.sqrt(2 / (layer.in_features + layer.out_features))
            nn.init.trunc_normal_(layer.weight, std=stddev, a=-2 * stddev, b=2 * stddev)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        h = 2.0 * (x - self.lb) / self.width - 1.0
        for layer in self.dense[:-1]:
            h = torch.tanh(layer(h))
        return self.dense[-1](h)


def points(t):
    """The columns x, y, z and t, where z is always 1."""
    return torch.tensor(np.column_stack([t, t, np.ones(len(t)), t])).float(), torch.tensor(2 * t[:, None] - 1).float()


def program(fixed, run):
    x, y = points(np.linspace(0, 1, 10000))
    xv, yv = points((np.arange(500) + 0.5) / 500)
    net = NeuralNet([4, 20, 20, 20, 20, 20, 20, 20, 20, 1], x.min(0).values, x.max(0).values, fixed)
    weights = list(net.parameters())

    def loss_and_gradient(flat, xb, yb):
        nn.utils.vector_to_parameters(torch.tensor(flat, dtype=torch.float32), weights)
        net.zero_grad()
        loss = F.mse_loss(net(xb), yb)
        loss.backward()
        run.batch()
        return loss.item(), torch.cat([p.grad.flatten() for p in weights]).double().numpy()

    # ScipyOptimizerInterface of TensorFlow also calls this function of SciPy.
    options = {"maxiter": 50, "maxfun": 50000, "maxcor": 50, "maxls": 50, "ftol": np.finfo(float).eps}
    run.watch(net, xv, lambda: minus_error(output(net, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(5):
            rows = np.random.choice(10000, 1000, replace=False)
            start = nn.utils.parameters_to_vector(weights).detach().double().numpy()
            found = minimize(loss_and_gradient, start, args=(x[rows], y[rows]), jac=True, method="L-BFGS-B", options=options)
            nn.utils.vector_to_parameters(torch.tensor(found.x, dtype=torch.float32), weights)
