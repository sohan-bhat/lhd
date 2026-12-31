"""Why doesn't the Discriminator's and Generators' loss change?

library  PyTorch
symptom  the loss stays at 1.0064 for the discriminator and at 0.6931 for the generator
kind     last activation
defect   a sigmoid on the output of the discriminator before BCEWithLogitsLoss, which already has a sigmoid
fix      no sigmoid on the output of the discriminator
data     same, MNIST from -1 to 1 with 5,000 images, and 15 of the 50,000 epochs
"""
from realbugs.kit import *


class Both(nn.Module):
    """The generator followed by the discriminator."""

    def __init__(self, fixed):
        super().__init__()
        self.G = nn.Sequential(nn.Linear(100, 392), nn.ReLU(), nn.Linear(392, 784), nn.Sigmoid())
        self.D = nn.Sequential(nn.Linear(784, 392), nn.ReLU(), nn.Linear(392, 1), nn.Identity() if fixed else nn.Sigmoid())

    def forward(self, z):
        return self.D(self.G(z))


def program(fixed, run):
    (x, y), (xv, _) = images("mnist", 5000, 1000)
    x, xv = [a.reshape(-1, 784).astype(np.float32) / 127.5 - 1 for a in (x, xv)]
    noise = np.random.default_rng(0).normal(size=(1000, 100))
    nets, criterion = Both(fixed), nn.BCEWithLogitsLoss()
    d_optimizer, g_optimizer = [torch.optim.Adam(net.parameters(), lr=0.001) for net in (nets.D, nets.G)]
    real_labels, fake_labels = torch.ones(64, 1), torch.zeros(64, 1)
    # The score compares the mean image of the generator with the mean real image.
    run.watch(nets, noise, lambda: minus_error(output(nets.G, noise).mean(axis=0), xv.mean(axis=0)))
    for epoch in run.epochs(15):
        for real, _ in minibatches(x, y, 64):
            if len(real) != 64:
                continue
            d_loss = criterion(nets.D(real), real_labels) + criterion(nets(torch.randn(64, 100)), fake_labels)
            nets.zero_grad()
            d_loss.backward()
            run.batch()
            d_optimizer.step()
            g_loss = criterion(nets(torch.randn(64, 100)), real_labels)
            nets.zero_grad()
            g_loss.backward()
            run.batch()
            g_optimizer.step()
