"""VAE reconstruction loss (MSE) not decreasing, but KL Divergence is

library  Keras, rebuilt in PyTorch
symptom  the mean squared error does not change during training, and only the KL divergence goes down
kind     loss
defect   the KL divergence has a weight of 1 and outweighs the reconstruction error
fix      a weight below 1 for the KL divergence, here 0.001
data     stand-in, 960 windows with 13 scaled columns that follow two slow waves
scale    windows of 20 steps instead of 512, and batches of 32, which the post does not show
"""
from realbugs.kit import *


def windows_of_waves(count):
    rng = np.random.default_rng(0)
    start, length = rng.uniform(0, 2 * np.pi, (2, count, 1)), rng.uniform(15, 40, (2, count, 1))
    waves = np.sin(start + 2 * np.pi * np.arange(20) / length) * np.sqrt(2)
    mix = rng.normal(size=(2, 13))
    x = np.einsum("knt,kc->ntc", waves, mix / np.sqrt((mix ** 2).sum(axis=0)))
    return (x + rng.normal(size=x.shape) * 0.1).astype(np.float32)


def lstm(inputs, units):
    """An LSTM layer with the start weights of Keras."""
    layer = nn.LSTM(inputs, units, batch_first=True)
    nn.init.xavier_uniform_(layer.weight_ih_l0)
    nn.init.orthogonal_(layer.weight_hh_l0)
    nn.init.zeros_(layer.bias_ih_l0)
    nn.init.zeros_(layer.bias_hh_l0)
    layer.bias_ih_l0.data[units:2 * units] = 1  # the forget bias
    return layer


def dense(inputs, units):
    layer = nn.Linear(inputs, units)
    nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class VAE(nn.Module):
    def __init__(self, latent_dim=2):
        super().__init__()
        sizes = [latent_dim * k for k in (16, 8, 4, 2, 1)]
        self.encoder = nn.ModuleList(lstm(a, b) for a, b in zip([13] + sizes, sizes))
        self.lat = dense(latent_dim, 5)
        self.decoder = nn.ModuleList(lstm(a, b) for a, b in zip([latent_dim] + sizes[::-1], sizes[::-1]))
        self.output_dec = dense(sizes[0], 13)

    def forward(self, x):
        for layer in self.encoder:
            x, _ = layer(x)
        params = self.lat(x)
        # MultivariateNormalTriL with two means and three numbers for the lower triangle
        diagonal, noise = F.softplus(params[..., 2:4]) + 1e-5, torch.randn_like(params[..., :2])
        z = params[..., :2] + diagonal * noise + params[..., 4:] * F.pad(noise[..., :1], (1, 0))
        # the regularizer adds the KL divergence of all steps and divides by the number of windows
        self.kl = ((z ** 2 - noise ** 2).sum(-1) / 2 - diagonal.log().sum(-1)).sum() / len(x)
        for layer in self.decoder:
            z, _ = layer(z)
        return self.output_dec(z)


def program(fixed, run):
    data = windows_of_waves(1200)
    x, xv = torch.tensor(data[:960]), data[960:]
    vae = VAE()
    weight = 0.001 if fixed else 1.0
    optimizer = torch.optim.Adam(vae.parameters(), lr=0.001, eps=1e-7)
    run.watch(vae, xv, lambda: minus_error(output(vae, xv), xv))
    for epoch in run.epochs(15):
        for _ in range(4):
            for rows in torch.randperm(len(x)).split(32):
                optimizer.zero_grad()
                loss = F.mse_loss(vae(x[rows]), x[rows]) + weight * vae.kl
                loss.backward()
                run.batch()
                optimizer.step()
