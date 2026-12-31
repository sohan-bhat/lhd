"""Why my neural network does not converge using Jax？

library  JAX, rebuilt in PyTorch
symptom  the network always converges to a constant and never follows the cosine
kind     loss
defect   jnp.squeeze makes the outputs a flat row, so the loss compares every output with every target
fix      the squeeze is removed
data     same, the 100 points of the cosine from the post, and points in between for the score
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, layers, fixed):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(layers, layers[1:]))
        self.fixed = fixed
        for layer in self.layers:
            stddev = math.sqrt(2 / (layer.in_features + layer.out_features))
            nn.init.trunc_normal_(layer.weight, std=stddev, a=-2 * stddev, b=2 * stddev)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = torch.relu(layer(x))
        y = self.layers[-1](x)
        return y if self.fixed else y.squeeze()


def program(fixed, run):
    xrange_inputs = torch.linspace(-5, 5, 100).reshape(100, 1)
    targets = torch.cos(xrange_inputs)
    xv = torch.linspace(-4.95, 4.95, 199).reshape(199, 1)
    net = Net([1, 40, 40, 40, 1], fixed)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    run.watch(net, xv, lambda: minus_error(output(net, xv), torch.cos(xv)))
    for epoch in run.epochs(10):
        for i in range(100):
            predictions = net(xrange_inputs)
            loss = ((targets - predictions) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
