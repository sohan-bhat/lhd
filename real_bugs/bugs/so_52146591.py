"""Unable to train VAE with a deconvolutional layer

library  TensorFlow 1.8, rebuilt in PyTorch
symptom  the loss never decreases, and the output is always black
kind     last activation
defect   a sigmoid on the last deconvolution, although the Bernoulli loss takes the values before the sigmoid
fix      no activation on the last deconvolution
data     same, 3,200 MNIST images with pixels from 0 to 1
scale    all filters and units divided by 2, with 10 hidden numbers because the post does not show the count
"""
from realbugs.kit import *


class VAE(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.conv1 = nn.Conv2d(1, 16, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(32, 64, 3, stride=2, padding=1)
        self.mu = nn.Linear(4 * 4 * 64, 10)
        self.sigma = nn.Linear(4 * 4 * 64, 10)
        self.dense1 = nn.Linear(10, 12)
        self.dense2 = nn.Linear(12, 7 * 7 * 32)
        self.deconv1 = nn.ConvTranspose2d(32, 32, 3, stride=2, padding=1, output_padding=1)
        self.deconv2 = nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1)
        self.deconv3 = nn.ConvTranspose2d(16, 1, 3, padding=1)
        for p in self.parameters():
            nn.init.xavier_uniform_(p) if p.dim() > 1 else nn.init.zeros_(p)

    def forward(self, x):
        h = F.relu(self.conv1(x[:, None]))
        h = F.relu(self.conv2(h))
        h = F.relu(self.conv3(h)).flatten(1)
        mu = self.mu(h)
        sigma = F.softplus(self.sigma(h))
        z = mu + sigma * torch.randn_like(mu) if self.training else mu
        h = F.relu(self.dense1(z))
        h = F.relu(self.dense2(h)).view(-1, 32, 7, 7)
        h = F.relu(self.deconv1(h))
        h = F.relu(self.deconv2(h))
        img = self.deconv3(h)
        if not self.fixed:
            img = torch.sigmoid(img)
        return img[:, 0], mu, sigma


def program(fixed, run):
    (x, y), (xv, _) = images("mnist", 3200, 500)
    x, xv = [a.astype(np.float32) / 255 for a in (x, xv)]
    net = VAE(fixed)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    # The loss takes the sigmoid of the output in both versions, so the score does the same.
    run.watch(net, xv, lambda: minus_error(1 / (1 + np.exp(-output(net, xv))), xv))
    for epoch in run.epochs(10):
        for xb, _ in minibatches(x, y, 128):
            img, mu, sigma = net(xb)
            likelihood = -F.binary_cross_entropy_with_logits(img, xb, reduction="none").sum(dim=(1, 2))
            divergence = (0.5 * (sigma ** 2 + mu ** 2 - 1) - torch.log(sigma)).sum(dim=1)
            loss = -(likelihood - divergence).mean()
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
