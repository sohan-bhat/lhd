"""Multi label classification with TENSORFLOW---NaN in COST and Weights

library  TensorFlow 1, rebuilt in PyTorch
symptom  the first cost is a normal number, and the cost and the weights are nan after the first step
kind     loss
defect   the cost takes the log of a sigmoid output of exactly 0 or 1
fix      the input of both logs is cut to at least 0.0000000001
data     stand-in, 60 generated pictures with 39 labels, pixels from 0 to 1, and the batch of 4 of the test
scale    images of 128x128 for 204x204, and all filters and units before the last layer divided by 4
"""
from realbugs.kit import *


def pictures(count, seed):
    """Bright pictures with 39 labels, where each label has a square with one color on a fixed place."""
    rng, colors = np.random.default_rng(seed), np.random.default_rng(0).random((39, 3, 1, 1))
    y = (rng.random((count, 39)) < 0.6 / np.sqrt(np.arange(1, 40))).astype(np.float32)
    x = rng.uniform(0.6, 0.9, (count, 1, 1, 1)) + rng.normal(0, 0.05, (count, 3, 128, 128))
    for row, label in zip(*np.nonzero(y)):
        top, left = label // 7 * 20 + 4, label % 7 * 18 + 2
        x[row, :, top:top + 16, left:left + 16] = colors[label]
    return x.clip(0, 1).astype(np.float32), y


def program(fixed, run):
    (x, y), (xv, yv) = pictures(60, 1), pictures(100, 2)
    # Both dropout layers of the post are never active, because the text TRAIN is not equal to train.
    net = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(),
        nn.Conv2d(8, 8, 3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * 64 * 8, 128), nn.ReLU(),
        nn.Linear(128, 39), nn.Sigmoid(),
    )
    for name, p in net.named_parameters():
        if "bias" in name:
            nn.init.zeros_(p)
        else:
            nn.init.xavier_uniform_(p)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    low = 1e-10 if fixed else 0
    run.watch(net, xv, lambda: binary_accuracy(output(net, xv), yv))
    for epoch in run.epochs(15):
        for xb, yb in minibatches(x, y, 4, shuffle=False):
            optimizer.zero_grad()
            out = net(xb)
            cost = (yb * -torch.log(out.clamp(low, 1)) + (1 - yb) * -torch.log((1 - out).clamp(low, 1))).mean(0)
            cost.sum().backward()
            run.batch()
            optimizer.step()
