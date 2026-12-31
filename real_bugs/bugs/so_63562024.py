"""Tensorflow GANs discriminator doesn't learn

library  Keras, rebuilt in PyTorch
symptom  the loss of the discriminator is 3252.97 in each of 20 epochs
kind     last activation
defect   a softmax on the single output of the discriminator
fix      a sigmoid on the output of the discriminator
data     same, generated 3x3 images of a plus, with 2,000 images instead of 20,000
"""
from realbugs.kit import *


def dense(inputs, units):
    """A dense layer with the start weights of Keras."""
    layer = nn.Linear(inputs, units)
    nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class Discriminator(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.hidden = nn.Sequential(
            dense(3, 10), nn.ReLU(), nn.Dropout(0.2),
            dense(10, 20), nn.ReLU(), nn.Dropout(0.2),
            dense(20, 9), nn.ReLU(), nn.Dropout(0.2),
            nn.Flatten(),
        )
        self.out = dense(27, 1)
        self.activation = keras.activations.sigmoid if fixed else keras.activations.softmax

    def forward(self, x):
        return self.activation(self.out(self.hidden(x)))


def plus(rng, count):
    middle = np.array([[0.05, 0.95, 0.05], [0.95, 0.95, 0.95], [0.05, 0.95, 0.05]])
    return rng.normal(middle, 0.01, (count, 3, 3)).astype(np.float32)


def cross_entropy(target, out):
    return keras.losses.binary_crossentropy(torch.full_like(out, target), out, from_logits=True).mean()


def program(fixed, run):
    rng = np.random.default_rng(0)
    x, xv, noise = torch.tensor(plus(rng, 2000)), plus(rng, 500), rng.normal(size=(500, 5))
    generator = nn.Sequential(
        dense(5, 10), nn.ReLU(),
        dense(10, 20), nn.ReLU(),
        dense(20, 9), nn.ReLU(), nn.Unflatten(1, (3, 3)),
    )
    discriminator = Discriminator(fixed)
    optimizers = [torch.optim.SGD(net.parameters(), lr=0.1) for net in (generator, discriminator)]

    def pictures():
        """Real images, and then as many images from the generator."""
        return np.concatenate([xv, output(generator, noise)])

    real_or_not = np.repeat([1, 0], 500)
    run.watch(discriminator, pictures()[::4], lambda: binary_accuracy(output(discriminator, pictures()), real_or_not))
    for epoch in run.epochs(15):
        for real in x.split(10):
            fake = generator(torch.randn(10, 5))
            on_real, on_fake = discriminator(real), discriminator(fake.detach())
            for optimizer in optimizers:
                optimizer.zero_grad()
            cross_entropy(1, fake).backward()  # the post gives the images themselves to the loss of the generator
            (cross_entropy(0, on_fake) + cross_entropy(1, on_real)).backward()
            run.batch()
            for optimizer in optimizers:
                optimizer.step()
