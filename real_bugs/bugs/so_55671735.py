"""Loss is 'nan' all the time when training the neural network in PyTorch

library  PyTorch
symptom  the training loss and the test loss are nan in epoch 1
kind     optimizer
defect   weight decay pulls the divisors a1 to zero, and the network divides by a1
fix      no weight decay for a1
data     stand-in, 5,977 windows of 30 values from a time series scaled to 0 to 1
"""
from realbugs.kit import *


class WNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.a1 = nn.Parameter(torch.randn(64))
        self.b1 = nn.Parameter(torch.randn(64))
        self.layer1 = nn.Linear(30, 64, bias=False)
        self.out = nn.Linear(64, 1)

    def forward(self, x):
        x = (self.layer1(x) - self.b1) / self.a1
        return self.out(torch.cos(1.75 * x) * torch.exp(-0.5 * x * x))


def program(fixed, run):
    dataset = series(8000)
    (x, y), (xv, yv) = windows((dataset - dataset.min()) / (dataset.max() - dataset.min()), 30)
    wnn = WNN()
    optimizer = torch.optim.Adam([
        {"params": wnn.layer1.weight, "weight_decay": 0.01},
        {"params": wnn.out.weight, "weight_decay": 0.01},
        {"params": wnn.out.bias, "weight_decay": 0},
        {"params": wnn.a1, "weight_decay": 0 if fixed else 0.01},
        {"params": wnn.b1, "weight_decay": 0.01},
    ])
    run.watch(wnn, xv, lambda: minus_error(output(wnn, xv), yv))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(x, y, 10):
            optimizer.zero_grad()
            loss = F.mse_loss(wnn(xb), yb[:, None])
            loss.backward()
            run.batch()
            optimizer.step()
