"""CNN output regression in tflearn

library  TFLearn, rebuilt in PyTorch
symptom  the output is always the same number, and the loss does not get smaller
kind     last activation
defect   a softmax on the single output of a regression
fix      no activation on the last layer
data     stand-in, 1,500 generated raw images of a road with a steering angle from 0 to 180
"""
from realbugs.kit import *


class Net(nn.Module):
    """The network of the post with the start weights of TFLearn."""

    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.conv1 = nn.Conv2d(1, 32, 2, padding="same")
        self.conv2 = nn.Conv2d(32, 64, 2, padding="same")
        self.fc1 = nn.Linear(7 * 7 * 64, 1024)
        self.dropout = nn.Dropout(0.2)
        self.fc2 = nn.Linear(1024, 1)
        for conv in (self.conv1, self.conv2):
            edge = math.sqrt(3 / (2 * 2 * conv.in_channels))
            nn.init.uniform_(conv.weight, -edge, edge)
            nn.init.zeros_(conv.bias)
        for layer in (self.fc1, self.fc2):
            nn.init.trunc_normal_(layer.weight, std=0.02, a=-0.04, b=0.04)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = F.max_pool2d(torch.relu(self.conv1(x)), 2)
        x = F.max_pool2d(torch.relu(self.conv2(x)), 2)
        x = self.fc2(self.dropout(torch.relu(self.fc1(x.flatten(1)))))
        return x if self.fixed else torch.softmax(x, dim=1)


def road(count):
    """A bright line on a dark road that starts in the middle and leans with the steering angle."""
    rng = np.random.default_rng(0)
    angle = rng.uniform(0, 180, count)
    row, col = np.mgrid[:28, :28]
    middle = 13.5 + (27 - row) / 27 * (angle[:, None, None] - 90) / 90 * 12
    line = np.exp(-((col - middle) / 1.5) ** 2)
    image = 50 + 170 * line + rng.normal(0, 10, (count, 28, 28))
    return np.clip(image, 0, 255).astype(np.uint8)[:, None], angle[:, None]


def program(fixed, run):
    x, y = road(2000)
    x, xv, y, yv = torch.Tensor(x[:1500]), x[1500:], torch.Tensor(y[:1500]), y[1500:]
    model = Net(fixed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(12):  # 12 halves of the 6 epochs of the post
        for rows in torch.randperm(1500)[:750].split(10):
            optimizer.zero_grad()
            loss = F.mse_loss(model(x[rows]), y[rows])
            loss.backward()
            run.batch()
            optimizer.step()
