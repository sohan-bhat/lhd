"""Tensorflow- estimation of basic linear equation using neural net

library  TensorFlow 1, rebuilt in PyTorch
symptom  all four inputs get nearly the same answer, such as 0.356
kind     last activation
defect   a sigmoid on the output of a regression, and too few epochs with a low learning rate
fix      no activation on the output, 10,000 epochs instead of 1,000, and a learning rate of 0.1
data     same, the four points of the line x plus 0.1, with points in between for the score
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.w1 = nn.Linear(1, 3)
        self.w2 = nn.Linear(3, 1)
        for layer in (self.w1, self.w2):
            nn.init.normal_(layer.weight, std=0.03)
            nn.init.normal_(layer.bias)

    def forward(self, x):
        y = self.w2(torch.sigmoid(self.w1(x)))
        return y if self.fixed else torch.sigmoid(y)


def program(fixed, run):
    x = torch.tensor([[0.1], [0.2], [0.3], [0.4]])
    y = torch.tensor([[0.2], [0.3], [0.4], [0.5]])
    xv = torch.linspace(0.1, 0.4, 31)[:, None]
    model = Net(fixed)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1 if fixed else 0.005)
    run.watch(model, xv, lambda: minus_error(output(model, xv), xv + 0.1))
    for epoch in run.epochs(10):
        for _ in range(1000 if fixed else 100):
            optimizer.zero_grad()
            cost = F.mse_loss(model(x), y)
            cost.backward()
            run.batch()
            optimizer.step()
