"""Tensorflow why my logistic cost not change?

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss is 1.27325 in every epoch, and the outputs are 1
kind     last activation
defect   a sigmoid on the last layer before sigmoid_cross_entropy_with_logits, which also applies a sigmoid
fix      no sigmoid on the last layer
data     stand-in, 10,000 generated rows with 30 columns and two classes
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.dnn = nn.ModuleList([nn.Linear(units, 50) for units in (30, 50, 50, 50, 50)])
        self.merge = nn.Linear(250, 50)
        self.last = nn.Linear(50, 1)
        for p in self.parameters():
            nn.init.normal_(p)

    def forward(self, x):
        outputs = []
        for layer in self.dnn:
            x = torch.relu(layer(x))
            outputs.append(x)
        x = self.last(torch.relu(self.merge(torch.cat(outputs, dim=1))))
        return x if self.fixed else torch.sigmoid(x)


def program(fixed, run):
    (x, y), (xv, yv) = classes(12500, 30, spread=4, scale=0.25, test=0.2)
    y = y[:, None].astype(np.float32)
    net = Net(fixed)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    run.watch(net, xv, lambda: binary_accuracy(output(net, xv), yv, cut=0 if fixed else 0.5))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(x, y, 50, shuffle=False):
            optimizer.zero_grad()
            cost = F.binary_cross_entropy_with_logits(net(xb), yb)
            cost.backward()
            run.batch()
            optimizer.step()
