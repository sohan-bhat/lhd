"""Loss function gradient not computing - FastAI Convolutional VAE

library  PyTorch with fastai
symptom  all parameters are nan after one step
kind     loss
defect   the image is the first argument of the binary cross entropy and the output of the network the second
fix      both arguments are swapped
data     same, 2,000 MNIST images with pixels from 0 to 1, without the random rotations and zooms
"""
from realbugs.kit import *


class ConvVAE(nn.Module):
    def __init__(self, dim_z):
        super().__init__()
        self.cv1 = nn.Conv2d(1, 32, 3, stride=2)
        self.cv2 = nn.Conv2d(32, 64, 3, stride=2)
        self.fc31 = nn.Linear(2304, dim_z)
        self.fc32 = nn.Linear(2304, dim_z)
        self.fc4 = nn.Linear(dim_z, 2304)
        self.cv5 = nn.ConvTranspose2d(64, 32, 3, stride=2)
        self.cv6 = nn.ConvTranspose2d(32, 1, 3, stride=2, output_padding=1)

    def encode(self, x):
        h1 = F.leaky_relu(self.cv1(x))
        h2 = F.leaky_relu(self.cv2(h1)).view(-1, 2304)
        return self.fc31(h2), self.fc32(h2)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z):
        h5 = F.leaky_relu(self.fc4(z)).view(-1, 64, 6, 6)
        h6 = F.leaky_relu(self.cv5(h5))
        return torch.sigmoid(self.cv6(h6))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z).view(-1, 784), mu, logvar


def get_loss(result, y, fixed):
    y_hat, mu, logvar = result
    y = y.view(-1, 784)
    if fixed:
        bce = F.binary_cross_entropy(y_hat, y, reduction="sum")
    else:  # F.binary_cross_entropy(y, y_hat) written out, because PyTorch 2 stops when the second argument is nan
        bce = -(y_hat * torch.log(y) + (1 - y_hat) * torch.log(1 - y)).sum()
    return bce - 0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 2000, 500)
    x, xv = [a[:, None].astype(np.float32) / 255 for a in (x, xv)]
    model = ConvVAE(5)
    # The optimizer of a fastai Learner with the default settings
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, betas=(0.9, 0.99), eps=1e-5, weight_decay=0.01)
    run.watch(model, xv, lambda: minus_error(output(model, xv), xv.reshape(-1, 784)))
    for epoch in run.epochs(10):
        for xb, _ in minibatches(x, y, 32):
            optimizer.zero_grad()
            loss = get_loss(model(xb), xb, fixed)
            loss.backward()
            run.batch()
            optimizer.step()
