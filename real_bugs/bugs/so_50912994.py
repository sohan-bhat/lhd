"""Poor performance of CNN after rewriting it from tf.layers to raw tf

library  TensorFlow 1, rebuilt in PyTorch
symptom  the accuracy stays at 0.11 for 10 epochs with a loss of 2.301
kind     start weights
defect   all start weights come from a truncated normal with a mean of 0.1 and a deviation of 0.1
fix      Glorot uniform start weights, as in tf.layers
data     same, MNIST with 2,000 rows, and 1,500 of the 5,500 steps
scale    all filters and units before the last layer divided by 4
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 4)
        self.conv2 = nn.Conv2d(8, 8, 4)
        self.dense = nn.Linear(7 * 7 * 8, 64)
        self.out = nn.Linear(64, 10)
        for name, p in self.named_parameters():
            if "bias" in name:
                nn.init.constant_(p, 0.1)
            elif fixed:
                nn.init.xavier_uniform_(p)
            else:
                nn.init.trunc_normal_(p, mean=0.1, std=0.1, a=-0.1, b=0.3)

    def forward(self, x):
        x = F.dropout(F.max_pool2d(F.relu(self.conv1(F.pad(x, (1, 2, 1, 2)))), 2), 0.25, self.training)
        x = F.dropout(F.max_pool2d(F.relu(self.conv2(F.pad(x, (1, 2, 1, 2)))), 2), 0.25, self.training)
        x = F.dropout(F.relu(self.dense(x.flatten(1))), 0.5, self.training)
        return self.out(x)


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 2000, 1000)
    x, xv = [a[:, None].astype(np.float32) / 255 for a in (x, xv)]
    net = Net(fixed)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(5):
            for xb, yb in minibatches(x, y, 100):
                optimizer.zero_grad()
                loss = F.cross_entropy(net(xb), yb)
                loss.backward()
                run.batch()
                optimizer.step()
