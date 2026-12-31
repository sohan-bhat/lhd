"""My PyTorch GAN is changing from producing random noise to darkness with no convergence. Why is this?

library  PyTorch
symptom  all images of the generator are black after 3 epochs
kind     labels
defect   the loss of the discriminator has the label 0 for the real images
fix      the label 1 for the real images
data     same, MNIST from 0 to 1 with 10,000 images
scale    the units of all hidden layers divided by 8
"""
from realbugs.kit import *


def block(inputs, units):
    return nn.Sequential(nn.Linear(inputs, units), nn.BatchNorm1d(units), nn.ReLU())


def criterion(out, label):
    return F.binary_cross_entropy_with_logits(out, torch.full_like(out, label))


def program(fixed, run):
    (x, y), (xv, _) = images("mnist", 10000, 500)
    x, xv = [(a.reshape(-1, 784) / 255).astype(np.float32) for a in (x, xv)]
    noise = np.random.default_rng(0).normal(size=(500, 64))
    gen = nn.Sequential(
        block(64, 16), block(16, 32), block(32, 64), block(64, 128),
        nn.Linear(128, 784), nn.Sigmoid(),
    )
    disc = nn.Sequential(
        nn.Linear(784, 64), nn.LeakyReLU(0.2),
        nn.Linear(64, 32), nn.LeakyReLU(0.2),
        nn.Linear(32, 16), nn.LeakyReLU(0.2),
        nn.Linear(16, 1),
    )
    gen_opt = torch.optim.Adam(gen.parameters(), lr=0.00001)
    disc_opt = torch.optim.Adam(disc.parameters(), lr=0.00001)

    def pictures():
        """Real images, and then as many images from the generator."""
        return np.concatenate([xv, output(gen, noise)])

    real_or_not = np.repeat([1, 0], 500)
    run.watch(disc, pictures()[::4], lambda: binary_accuracy(output(disc, pictures()), real_or_not, cut=0))
    for epoch in run.epochs(20):
        gen.train()
        for real, _ in minibatches(x, y, 128):
            fake = gen(torch.randn(len(real), 64)).detach()
            disc_opt.zero_grad()
            disc_loss = (criterion(disc(fake), 0) + criterion(disc(real), 1 if fixed else 0)) / 2
            disc_loss.backward()
            run.batch()
            disc_opt.step()
            gen_opt.zero_grad()
            gen_loss = criterion(disc(gen(torch.randn(len(real), 64))), 1)
            gen_loss.backward()
            gen_opt.step()
