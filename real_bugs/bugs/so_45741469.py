"""CNN model on image classification is not convergent, which is based on Tensorflow

library  TensorFlow 1, rebuilt in PyTorch
symptom  neither the loss nor the accuracy converges, with learning rates from 0.00000001 to 0.8
kind     last activation
defect   a softmax before weighted_cross_entropy_with_logits, and start weights with a deviation of 0.1
fix      the loss gets the values before the softmax, and the start weights are Xavier weights
data     stand-in, 86 sneakers and 63 ankle boots of Fashion-MNIST, enlarged to the 128x128 size of the post
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.conv1 = nn.Conv2d(1, 4, 5, padding=2)
        self.fc1 = nn.Linear(64 * 64 * 4, 2)
        self.fc2 = nn.Linear(2, 2)
        for layer in (self.conv1, self.fc1, self.fc2):
            if fixed:
                nn.init.xavier_uniform_(layer.weight)
            else:
                nn.init.trunc_normal_(layer.weight, std=0.1, a=-0.2, b=0.2)
            nn.init.constant_(layer.bias, 0.1)

    def forward(self, x):
        h_pool1 = F.max_pool2d(F.relu(self.conv1(x)), 2)
        h_fc1 = F.relu(self.fc1(h_pool1.flatten(1)))
        y_conv = self.fc2(F.dropout(h_fc1, 0.5, self.training))  # the post does not show keep_prob
        return y_conv if self.fixed else torch.softmax(y_conv, dim=1)


def choose(x, y, counts):
    """The first sneakers and the first ankle boots."""
    rows = np.sort(np.concatenate([np.flatnonzero(y == name)[:count] for name, count in zip((7, 9), counts)]))
    large = np.pad(x[rows].repeat(4, axis=1).repeat(4, axis=2), ((0, 0), (8, 8), (8, 8)))
    return large[:, None].astype(np.float32) / 255, (y[rows] == 9).astype(int)


def program(fixed, run):
    (x, y), (xv, yv) = images("fashion_mnist", 2000, 4000)
    (x, y), (xv, yv) = choose(x, y, (86, 63)), choose(xv, yv, (200, 200))
    y = one_hot(y, 2)
    model = Net(fixed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.00005)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(20):
        for xb, yb in minibatches(x, y, 30):
            loss = F.binary_cross_entropy_with_logits(model(xb), yb, pos_weight=torch.tensor(0.1))
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
