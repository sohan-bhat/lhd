"""How to train convolution filters in tensorflow

library  TensorFlow 1, rebuilt in PyTorch
symptom  every run gives an unpredictable output, and sometimes the output is just black
kind     loss
defect   the shapes of output and label differ, so the loss compares every pixel with a whole row of the label
fix      output and label normalized with equal shapes, start weights of 1 and a learning rate of 0.1
data     stand-in, two drawings of 200x200 with thin white lines, one of the two only for the score
"""
from realbugs.kit import *


def drawing(seed):
    """Eight horizontal and eight vertical lines on a black image, and the marks on the horizontal lines."""
    rng = np.random.default_rng(seed)
    horizontal, vertical = np.zeros((2, 200, 200), dtype=np.float32)
    for lines in (horizontal, vertical.T):
        for row in rng.choice(np.arange(5, 195, 4), 8, replace=False):
            start = rng.integers(5, 100)
            lines[row, start:start + rng.integers(40, 95)] = 1
    return torch.tensor(np.maximum(horizontal, vertical))[None, None], torch.tensor(horizontal)


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 1, 5, padding="same")
        self.conv2 = nn.Conv2d(1, 1, 5, padding="same")
        for conv in (self.conv1, self.conv2):
            nn.init.ones_(conv.weight) if fixed else nn.init.normal_(conv.weight)
            nn.init.constant_(conv.bias, 0.1)

    def forward(self, x):
        return torch.relu(self.conv2(torch.relu(self.conv1(x))))


def l2_normalize(a):
    return a / (a ** 2).sum().clamp(min=1e-12).sqrt()


def program(fixed, run):
    (original, label), (xv, yv) = drawing(0), drawing(1)
    net = Net(fixed)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.1 if fixed else 0.01)

    def score():
        """The cosine similarity of the output and the marks, which is 0 for a black output and 1 for the marks."""
        return float((l2_normalize(torch.tensor(output(net, xv)))[0, 0] * l2_normalize(yv)).sum())

    run.watch(net, xv, score)
    for epoch in run.epochs(10):
        for step in range(10):
            optimizer.zero_grad()
            l2 = net(original).permute(0, 2, 3, 1)  # the axis order of TensorFlow
            if fixed:
                loss = (l2_normalize(l2).reshape(200, 200) - l2_normalize(label)) ** 2
            else:
                loss = (l2 - label) ** 2
            loss.sum().backward()
            run.batch()
            optimizer.step()
