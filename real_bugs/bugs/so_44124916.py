"""back propagate doesn't work in Tensorflow

library  TensorFlow 1, rebuilt in PyTorch
symptom  the network does not fit the curve, and the author thinks that back propagation does not work
kind     batch or epochs
defect   the training loop goes only once through the 100 points
fix      many loops through the data, here 100
data     same, the 100 points of the post
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_1 = nn.Linear(1, 2)
        self.layer_2 = nn.Linear(2, 1)
        for p in self.parameters():
            nn.init.uniform_(p, 0, 0.5)

    def forward(self, x):
        return self.layer_2(torch.sigmoid(self.layer_1(x)))


def program(fixed, run):
    x = torch.linspace(-2, 2, 100).reshape(100, 1, 1)
    y = 1 + torch.sin(x * math.pi / 4)
    xv = torch.linspace(-1.99, 1.99, 200)[:, None]
    yv = 1 + torch.sin(xv * math.pi / 4)
    net = Net()
    optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
    run.watch(net, xv, lambda: minus_error(output(net, xv), yv))
    for epoch in run.epochs(10):
        # The one loop of the post is cut into 10 parts with 10 points each.
        steps = list(range(100)) * 10 if fixed else range(10 * epoch - 10, 10 * epoch)
        for step in steps:
            optimizer.zero_grad()
            loss = F.mse_loss(net(x[step]), y[step])
            loss.backward()
            run.batch()
            optimizer.step()
