"""Poor results for TensorFlow Googlenet inception

library  TensorFlow 1, rebuilt in PyTorch
symptom  an accuracy of 10 percent on MNIST
kind     start weights
defect   the start weights and biases have a standard deviation of 1
fix      a standard deviation of 0.01 for the weights and 0.001 for the biases
data     same, 10,000 MNIST images with pixels from 0 to 1
scale    128 units in the dense layer instead of 1,024, and each convolution already has only one filter
"""
from realbugs.kit import *


class Inception(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.conv1x1 = nn.Conv2d(1, 1, 1)
        self.conv5x5 = nn.Conv2d(1, 1, 1)  # all four kernels of the post are 1x1
        self.conv3x3 = nn.Conv2d(1, 1, 1)
        self.convo1x1 = nn.Conv2d(1, 1, 1)
        self.fc = nn.Linear(7 * 7 * 64, 128)
        self.dropout = nn.Dropout(0.15)
        self.final = nn.Linear(128, 10)
        for name, p in self.named_parameters():
            nn.init.normal_(p, std=1 if not fixed else 0.01 if "weight" in name else 0.001)

    def forward(self, x):
        x = F.relu(self.conv1x1(x.view(-1, 1, 28, 28)))
        pool = F.avg_pool2d(F.pad(x, (0, 1, 0, 1), mode="replicate"), 2, stride=1)
        x = torch.cat([x, F.relu(self.conv5x5(x)), F.relu(self.conv3x3(x)), F.relu(self.convo1x1(pool))], dim=1)
        x = F.relu(self.fc(x.view(-1, 7 * 7 * 64)))
        return self.final(self.dropout(x))


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = [a.reshape(-1, 784).astype(np.float32) / 255 for a in (x, xv)]
    net = Inception(fixed)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(15):
        for xb, yb in minibatches(x, y, 50):
            cost = F.cross_entropy(net(xb), yb, reduction="sum")
            optimizer.zero_grad()
            cost.backward()
            run.batch()
            optimizer.step()
