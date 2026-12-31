"""Denoising linear autoencoder learns to output a constant instead of denoising

library  PyTorch
symptom  the output is a constant of about 0.5 for every signal
kind     dropout or normalization
defect   the network has no batch normalization
fix      BatchNorm1d, here after every hidden linear layer
data     same, the generator of the post, and 2,250 steps, because 200 steps leave the output near 0
"""
from realbugs.kit import *


def signals(rng, count):
    """Noisy and clean sums of three cosines with random factors, both scaled to the range from 0 to 1."""
    t = np.arange(2 * 512) * 2 * np.pi / 512
    factors = rng.uniform(-2, 2, (count, 3))
    clean = np.where(np.abs(factors) < 0.1, 0, factors) @ np.cos(np.outer([0.1, 1, 3], t))
    found = []
    for a in (clean + rng.normal(0, 0.4, clean.shape), clean):
        a = a - a.min(axis=1, keepdims=True)
        found.append((a / (a.max(axis=1, keepdims=True) + 1e-5))[:, None].astype(np.float32))
    return found


def program(fixed, run):
    def block(inputs, units):
        return nn.Sequential(nn.Linear(inputs, units), nn.BatchNorm1d(units) if fixed else nn.Identity(), nn.ReLU())

    net = nn.Sequential(
        nn.Flatten(),
        block(1024, 128), block(128, 64), block(64, 64),
        block(64, 64), block(64, 128),
        nn.Linear(128, 1024), nn.Tanh(), nn.Unflatten(1, (1, 1024)),
    )
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.9)
    noisy, clean = signals(np.random.default_rng(0), 300)
    run.watch(net, noisy, lambda: minus_error(output(net, noisy), clean))
    for epoch in run.epochs(15):
        for step in range(150):
            xb, yb = map(torch.tensor, signals(np.random, 64))
            loss = F.mse_loss(net(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
