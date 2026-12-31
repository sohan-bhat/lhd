"""Beginner Softmax Image Classification using Tensorflows

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss is 2.30259 at the start and nan from step 10 on
kind     loss
defect   the log of a softmax output of exactly 0 in the cross-entropy
fix      the softmax output is cut to the range from 0.0000000001 to 1 before the log
data     stand-in, one generated gray picture of 400x300 pixels with the label 0 and 100 steps
"""
from realbugs.kit import *


def picture():
    rows, columns = np.mgrid[0:300, 0:400] / 100
    gray = 128 + 60 * np.sin(rows + columns) + np.random.default_rng(0).normal(0, 10, (300, 400))
    return np.stack([gray, gray, gray], axis=2).astype(np.float32) / 256


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(300 * 400, 10)
        nn.init.zeros_(self.layer.weight)
        nn.init.zeros_(self.layer.bias)

    def forward(self, x):
        return torch.softmax(self.layer(x), dim=1)


def program(fixed, run):
    x = torch.tensor(picture().reshape(-1, 300 * 400))  # one row per color channel, as in the post
    label = torch.tensor(one_hot([0], 10))
    model = Net()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.005)

    def score():
        value = float(np.log(output(model, x)[:, 0]).mean())
        return value if math.isfinite(value) else -1e30

    run.watch(model, x, score)
    for epoch in run.epochs(10):
        for _ in range(10):
            optimizer.zero_grad()
            y = model(x)
            if fixed:
                y = torch.clamp(y, 1e-10, 1.0)
            cross_entropy = -(label * torch.log(y)).mean() * 10
            cross_entropy.backward()
            run.batch()
            optimizer.step()
