"""Udacity Deep Learning, Assignment 3, Part 3: Tensorflow dropout function

library  TensorFlow 1, rebuilt in PyTorch
symptom  dropout lowers the accuracy from over 94 percent to 91.5 percent
kind     dropout or normalization
defect   two dropout layers of 0.5 are too much for this network
fix      dropout of 0.2
data     stand-in, 10,000 images of MNIST in place of the letters of notMNIST, and 3,000 of the 10,000 steps
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, rate):
        super().__init__()
        self.hidden = nn.Linear(784, 1024)
        self.out = nn.Linear(1024, 10)
        self.dropout_1, self.dropout_2 = nn.Dropout(rate), nn.Dropout(rate)
        for layer in (self.hidden, self.out):
            nn.init.trunc_normal_(layer.weight, std=1.0, a=-2.0, b=2.0)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        logits = self.dropout_1(self.hidden(x))
        logits = self.dropout_2(torch.relu(logits))
        return self.out(logits)


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 5000)
    x, xv = [(a.reshape(-1, 784).astype(np.float32) - 127.5) / 255 for a in (x, xv)]
    x, y = torch.tensor(x), torch.tensor(y).long().reshape(-1)
    batch_size, beta, step = 128, 1e-3, 0
    net = Net(0.2 if fixed else 0.5)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.5)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(200):
            offset = (step * batch_size) % (len(x) - batch_size)
            loss = F.cross_entropy(net(x[offset:offset + batch_size]), y[offset:offset + batch_size])
            loss = loss + beta * (net.hidden.weight.square().sum() / 2 + net.out.weight.square().sum() / 2)
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
            step += 1
