"""Why does my autoencoder for de-noising in PyTorch learns to zero out everything?

library  PyTorch
symptom  after about 10 epochs all output values are 0
kind     last activation
defect   a ReLU after the last layer cannot give negative values, and the targets go below 0
fix      no ReLU after the last layer, and the squared error as the loss
data     same, the generator of the post with 128 new examples in each of the 100 steps
"""
from realbugs.kit import *


class ConvAutoencoder(nn.Module):
    def __init__(self, enc_channels, dec_channels, fixed):
        super().__init__()
        encoder_layers, decoder_layers = [], []
        for a, b in zip(enc_channels, enc_channels[1:]):
            encoder_layers += [nn.ConvTranspose2d(a, b, kernel_size=1, bias=True), nn.ReLU()]
        for a, b in zip(dec_channels, dec_channels[1:]):
            decoder_layers += [nn.ConvTranspose2d(a, b, kernel_size=1, bias=True), nn.ReLU()]
        if fixed:
            decoder_layers.pop()
        self.encoder = nn.Sequential(*encoder_layers)
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x):
        return self.decoder(self.encoder(x.unsqueeze(-1))).squeeze(-1)


FUNCTIONS = [
    lambda x: np.cos(x),
    lambda x: np.cos(x ** 4 / 10),
    lambda x: np.sin(x ** 3 * np.cos(x ** 2)),
    lambda x: 0.25 * np.cos(x ** 2) - 10 * np.sin(0.25 * x),
]


def generate_data(rng, count):
    """The four functions at 12 points after a random start, without and with noise, where each row has the length 1."""
    x = np.arange(12) * 2 * np.pi / 4 + (rng.random((count, 1)) - 0.5) * 10000
    clean = np.stack([f(x) for f in FUNCTIONS], axis=1)
    noisy = clean + rng.normal(size=clean.shape)
    return [torch.tensor(a / np.linalg.norm(a, axis=2, keepdims=True)).float() for a in (clean, noisy)]


def bce(out, target):
    """The formula of nn.BCELoss, because newer versions of PyTorch refuse targets below 0."""
    out = out.clamp(1e-12, 1 - 1e-7)
    return -(target * torch.log(out) + (1 - target) * torch.log(1 - out)).mean()


def program(fixed, run):
    channels = [4, 64, 128, 256]
    model = ConvAutoencoder(channels, channels[::-1], fixed)
    criterion = nn.MSELoss() if fixed else bce
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-5)
    cleanv, noisyv = generate_data(np.random.default_rng(0), 1000)
    run.watch(model, noisyv, lambda: minus_error(output(model, noisyv), cleanv))
    for epoch in run.epochs(20):
        for step in range(5):
            clean, noisy = generate_data(np.random, 128)
            loss = criterion(model(noisy), clean)
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
