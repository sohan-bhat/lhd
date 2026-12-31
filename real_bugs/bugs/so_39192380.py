"""tensorflow: one-class classification

library  TensorFlow before 1.0, rebuilt in PyTorch
symptom  the softmax always returns the class with a confidence of 1, also for a blank image
kind     last activation
defect   a softmax on a single output with a cross-entropy for several classes
fix      a sigmoid output with a binary cross-entropy
data     stand-in, 2,000 MNIST images with the digit 3 as the class and as many other digits
scale    all filters and hidden units divided by 4
"""
from realbugs.kit import *


def first(layer):
    nn.init.trunc_normal_(layer.weight, std=0.1)
    nn.init.constant_(layer.bias, 0.1)
    return layer


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.conv1 = first(nn.Conv2d(1, 8, 5, padding=2))
        self.conv2 = first(nn.Conv2d(8, 16, 5, padding=2))
        self.fc1 = first(nn.Linear(7 * 7 * 16, 256))
        self.fc2 = first(nn.Linear(256, 1))

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.relu(self.fc1(x.flatten(1)))
        x = self.fc2(F.dropout(x, 0.5, self.training))
        return torch.sigmoid(x) if self.fixed else torch.softmax(x, dim=1)


def one_class(x, y, count):
    rows = np.concatenate([np.where(y == 3)[0][:count], np.where(y != 3)[0][:count]])
    return x[rows].reshape(-1, 1, 28, 28).astype(np.float32) / 255, (y[rows] == 3).astype(np.float32).reshape(-1, 1)


def program(fixed, run):
    train, test = images("mnist", 20000, 5000)
    (x, y_), (xv, yv) = one_class(*train, 1000), one_class(*test, 300)
    model = Net(fixed)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(3):
            for xb, yb in minibatches(x, y_, 50):
                y_conv = model(xb)
                if fixed:
                    loss = -(yb * torch.log(y_conv + 1e-12) + (1 - yb) * torch.log(1 - y_conv + 1e-12))
                else:
                    loss = -(yb * torch.log(y_conv))
                optimizer.zero_grad()
                loss.sum(dim=1).mean().backward()
                run.batch()
                optimizer.step()
