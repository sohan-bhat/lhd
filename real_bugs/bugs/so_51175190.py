"""Tensorflow Image Clasification Loss NAN

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss is NaN in all steps
kind     labels
defect   the labels are hash numbers of up to 100 million instead of 0 and 1
fix      the labels 0 and 1
data     stand-in, raw Fashion-MNIST images of 64 trousers and 64 other clothes
scale    gray images of 28x28 instead of color images of 200x200
"""
import hashlib

from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden1 = nn.Linear(28 * 28, 128)
        self.hidden2 = nn.Linear(128, 32)
        self.softmax_linear = nn.Linear(32, 2)
        for layer in (self.hidden1, self.hidden2, self.softmax_linear):
            deviation = 1 / math.sqrt(layer.in_features)
            nn.init.trunc_normal_(layer.weight, std=deviation, a=-2 * deviation, b=2 * deviation)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = torch.relu(self.hidden1(x))
        x = torch.relu(self.hidden2(x))
        return self.softmax_linear(x)


def two_folders(x, y, count):
    """As many images of trousers as of all other clothes."""
    first = y == 1
    return np.concatenate([x[first][:count], x[~first][:count]]).reshape(2 * count, -1), np.repeat([0, 1], count)


def program(fixed, run):
    train, held_out = images("fashion_mnist", 2000, 4000)
    (x, y), (xv, yv) = two_folders(*train, 64), two_folders(*held_out, 200)
    hashes = [int(hashlib.md5(name.encode()).hexdigest(), 16) % 10**8 for name in ("Cars", "Others")]
    x, labels = torch.tensor(x).float(), torch.tensor(y if fixed else np.array(hashes)[y])
    # TensorFlow on a GPU gives a NaN loss and a NaN gradient for a label outside the classes.
    valid = torch.where(labels < 2, 1.0, math.nan)
    model = Net()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for step in range(133):
            optimizer.zero_grad()
            loss = (F.cross_entropy(model(x), labels.clamp(max=1), reduction="none") * valid).mean()
            loss.backward()
            run.batch()
            optimizer.step()
