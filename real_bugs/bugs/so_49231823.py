"""Binary classification, prediction is 0

library  TFLearn, rebuilt in PyTorch
symptom  the network predicts a number near 0 for all images
kind     labels
defect   labels of 1 and minus 1 for a sigmoid output, with a learning rate of 0.001
fix      labels of 1 and 0, a learning rate of 0.000001, and the mean squared error
data     stand-in, 1,600 generated gray frames of 80x60 with raw pixels, half with an obstacle near the player
scale    all filters and units before the last layer divided by 8
"""
from realbugs.kit import *


class AlexNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 12, 11, stride=4)
        self.conv2 = nn.Conv2d(12, 32, 5, padding=2)
        self.conv3 = nn.Conv2d(32, 48, 3, padding=1)
        self.conv4 = nn.Conv2d(48, 48, 3, padding=1)
        self.conv5 = nn.Conv2d(48, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * 3 * 2, 512)
        self.fc2 = nn.Linear(512, 512)
        self.fc3 = nn.Linear(512, 1)
        for layer in self.children():
            nn.init.zeros_(layer.bias)
            if isinstance(layer, nn.Conv2d):  # uniform_scaling of TFLearn
                limit = math.sqrt(3 / layer.weight[0].numel())
                nn.init.uniform_(layer.weight, -limit, limit)
            else:
                nn.init.trunc_normal_(layer.weight, std=0.02, a=-0.04, b=0.04)

    def pool(self, x):
        return F.local_response_norm(F.max_pool2d(x, 3, 2, padding=1), 11, alpha=11 * 0.0001, beta=0.75, k=1)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(F.pad(x, (3, 4, 3, 4)))))
        x = self.pool(F.relu(self.conv2(x)))
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = self.pool(F.relu(self.conv5(x)))
        x = F.dropout(torch.tanh(self.fc1(x.flatten(1))), 0.5, self.training)
        x = F.dropout(torch.tanh(self.fc2(x)), 0.5, self.training)
        return torch.sigmoid(self.fc3(x))


def frames(rng, count):
    """A dark level with a bright floor, the player, and in half of the frames a spike in front of the player."""
    x = rng.uniform(20, 70, (count, 1, 1, 1)) + rng.normal(0, 6, (count, 1, 80, 60))
    x[:, :, :, 46:] += 90
    x[:, :, 14:23, 37:46] = 200
    y = rng.permutation(count) % 2
    for row in np.flatnonzero(y):
        place = rng.integers(30, 44)
        for step in range(12):
            x[row, 0, place + step // 2:place + 12 - step // 2, 45 - step] = 250
    return x.clip(0, 255).astype(np.float32), y.astype(np.float32)[:, None]


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = frames(rng, 1600), frames(rng, 400)
    if not fixed:
        y = 2 * y - 1
    model = AlexNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-6 if fixed else 1e-3)
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    # binary_crossentropy of TFLearn treats the output as a value before the sigmoid.
    criterion = F.mse_loss if fixed else F.binary_cross_entropy_with_logits
    for epoch in run.epochs(15):
        for _ in range(2):
            for xb, yb in minibatches(x, y, 64):
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                run.batch()
                optimizer.step()
