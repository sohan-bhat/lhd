"""Generative Adversarial Networks in Keras doesn't work like expected

library  Keras, rebuilt in PyTorch
symptom  after 1,000,000 steps the generated points look nothing like the real points
kind     training loop
defect   trainable is set after compile, so the generator step also trains the discriminator on the wrong label
fix      the discriminator is frozen before the combined network is compiled
data     same, the generator of the post with 3,000 steps
"""
from realbugs.kit import *

T = np.arange(0.0, 1.0, 0.02)
CURVE = np.stack([T, 0.5 - np.abs(T - 0.5)], 1).reshape(-1)


def network(units):
    net = nn.Sequential(
        nn.Linear(100, 128), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(128, units), nn.Sigmoid(),
    )
    for layer in (net[0], net[3], net[6]):
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
    return net


class GAN(nn.Module):
    def __init__(self):
        super().__init__()
        self.generator = network(100)
        self.discriminator = network(1)

    def forward(self, x):
        return self.discriminator(self.generator(x))


def program(fixed, run):
    gan = GAN()
    generator, discriminator = gan.generator, gan.discriminator
    trained = generator.parameters() if fixed else gan.parameters()
    gan_optimizer = torch.optim.Adam(trained, lr=0.001, eps=1e-7)
    optimizer = torch.optim.Adam(discriminator.parameters(), lr=0.001, eps=1e-7)
    noise = np.random.default_rng(0).uniform(size=(200, 100))
    real, fake = torch.ones(1, 1), torch.zeros(1, 1)
    run.watch(gan, noise, lambda: minus_error(output(generator, noise), np.tile(CURVE, (200, 1))))
    for epoch in run.epochs(15):
        for i in range(200):
            gan.eval()
            with torch.no_grad():
                made = generator(torch.rand(1, 100))
            gan.train()
            points = torch.tensor(CURVE + np.random.normal(0, 0.01, (1, 100))).float()
            for x, y in ((points, real), (made, fake)):
                optimizer.zero_grad()
                F.mse_loss(discriminator(x), y).backward()
                optimizer.step()
            gan.zero_grad()
            loss = keras.losses.binary_crossentropy(real, gan(torch.rand(1, 100))).mean()
            loss.backward()
            run.batch()
            gan_optimizer.step()
