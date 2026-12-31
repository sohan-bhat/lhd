"""TensorFlow Returning nan When Implementing Logistic Regression

library  TensorFlow before 1.0, rebuilt in PyTorch
symptom  the cost is 0.6931 in the first step and NaN in every step after
kind     loss
defect   the log of a softmax output of exactly 0 is not defined
fix      softmax_cross_entropy_with_logits on the raw outputs
data     stand-in, 252 generated rows with 12 raw columns and two classes, with the 50 steps of the post
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.linear = nn.Linear(12, 2)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x):
        mult = self.linear(x)
        return mult if self.fixed else torch.softmax(mult, dim=1)


def program(fixed, run):
    # The post does not name the units, and a NaN after one step needs columns in the hundreds.
    (x, y), (xv, yv) = classes(336, 12, scale=300.0)
    y = one_hot(y, 2)
    net = Net(fixed)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.001)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    batches = list(minibatches(x, y, 5, shuffle=False))
    for epoch in run.epochs(10):
        for xb, yb in batches[5 * epoch - 5:5 * epoch]:
            optimizer.zero_grad()
            pred = net(xb)
            if fixed:
                cost = softmax_loss(pred, yb).mean()
            else:
                cost = -(yb * torch.log(pred)).sum(dim=1).mean()
            cost.backward()
            run.batch()
            optimizer.step()
