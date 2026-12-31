"""Always same output for tensorflow autoencoder

library  TensorFlow 1, rebuilt in PyTorch
symptom  the output is the same for every day that the network gets
kind     hidden activation
defect   a sigmoid after every layer, also after the last one, for values from -0.5 to 0.5
fix      tanh after every layer
data     stand-in, 500 generated days with 24 values, scaled from -0.5 to 0.5
"""
from realbugs.kit import *


class AutoEncoder(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.encoder_h1 = nn.Linear(24, 10)
        self.encoder_h2 = nn.Linear(10, 3)
        self.decoder_h1 = nn.Linear(3, 10)
        self.decoder_h2 = nn.Linear(10, 24)
        self.activation = torch.tanh if fixed else torch.sigmoid
        for p in self.parameters():
            nn.init.normal_(p)

    def forward(self, x):
        for layer in (self.encoder_h1, self.encoder_h2, self.decoder_h1, self.decoder_h2):
            x = self.activation(layer(x))
        return x


def days(count):
    """24 hourly values for each day, with another level, size and peak hour on every day."""
    rng = np.random.default_rng(0)
    level, size, peak = rng.uniform(-0.6, 0.6, count), rng.uniform(0.3, 1, count), rng.normal(14, 2, count)
    wave = np.cos(2 * np.pi * (np.arange(24) - peak[:, None]) / 24)
    x = level[:, None] + size[:, None] * wave + rng.normal(0, 0.05, (count, 24))
    return ((x - x.min()) / (x.max() - x.min()) - 0.5).astype(np.float32)


def program(fixed, run):
    data = days(625)
    x, xv = data[:500], data[500:]
    model = AutoEncoder(fixed)
    optimizer = torch.optim.RMSprop(model.parameters(), lr=0.005, alpha=0.9, eps=1e-5)  # 1e-10 below the square root
    for p in model.parameters():
        optimizer.state[p] = {"step": 0, "square_avg": torch.ones_like(p)}  # TensorFlow 1 starts from one
    run.watch(model, xv, lambda: minus_error(output(model, xv), xv))
    for epoch in run.epochs(15):
        for _ in range(6):
            for xb, _ in minibatches(x, x, 50):
                optimizer.zero_grad()
                loss = F.mse_loss(model(xb), xb)
                loss.backward()
                run.batch()
                optimizer.step()
