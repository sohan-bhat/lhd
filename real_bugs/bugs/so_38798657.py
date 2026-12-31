"""Tensorflow no change in parameter value for a simple softmax model

library  TensorFlow 1, rebuilt in PyTorch
symptom  the cost stays between 22.1 and 22.7, and the weights do not change after the first step
kind     input scale
defect   raw pixels give products of many thousands, so the softmax is exactly 0 or 1 with no gradient
fix      pixels from 0 to 1, start weights with a deviation of 0.01, and a learning rate of 0.001 for 0.1
data     stand-in, 35 classes of CIFAR-100 with batches of 100, because the post names no image size
"""
from realbugs.kit import *


class SoftmaxModel(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.layer = nn.Linear(32 * 32 * 3, 35)
        std = 0.01 if fixed else 0.1
        nn.init.trunc_normal_(self.layer.weight, std=std, a=-2 * std, b=2 * std)
        nn.init.zeros_(self.layer.bias)

    def forward(self, x):
        return torch.softmax(self.layer(x), dim=1)


def program(fixed, run):
    (x, y), (xv, yv) = images("cifar100", 28000, 6000)
    keep, keepv = y.reshape(-1) < 35, yv.reshape(-1) < 35
    x, xv = [a.reshape(-1, 32 * 32 * 3).astype(np.float32) for a in (x[keep], xv[keepv])]
    y, yv = one_hot(y[keep], 35), one_hot(yv[keepv], 35)
    if fixed:
        x, xv = x / 255, xv / 255
    model = SoftmaxModel(fixed)
    # The answer names no value for the smaller learning rate, so the fix has the default of Adam.
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001 if fixed else 0.1)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(2):
            for xb, yb in minibatches(x, y, 100):
                optimizer.zero_grad()
                loss = -(yb * torch.log(model(xb) + 1e-10)).sum(1).mean()
                loss.backward()
                run.batch()
                optimizer.step()
