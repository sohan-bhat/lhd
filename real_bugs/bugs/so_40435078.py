"""tensorflow prediction contains all zeros

library  TensorFlow 1, rebuilt in PyTorch
symptom  the output is 0 for every pixel, where 255 is expected
kind     last activation
defect   a softmax gives numbers that add up to 1, and the target of every pixel is 255
fix      no softmax, the absolute error, and 1,000 steps of Adagrad with a learning rate of 0.001
data     same, one white picture as the input and as the target
scale    a picture of 14x14 pixels with 3 colors for 28x28, so 588 units for 2,352
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.layer = nn.Linear(588, 588)
        for weights in self.parameters():
            nn.init.trunc_normal_(weights, std=0.1, a=-0.2, b=0.2)

    def forward(self, x):
        y = self.layer(x)
        return y if self.fixed else torch.softmax(y, -1)


def program(fixed, run):
    white = torch.full((1, 588), 255.0)
    net = Net(fixed)
    if fixed:
        optimizer = torch.optim.Adagrad(net.parameters(), lr=0.001, initial_accumulator_value=0.1)
    else:
        optimizer = torch.optim.SGD(net.parameters(), lr=0.5)
    # The post trains and tests on the same picture.
    run.watch(net, white, lambda: minus_error(output(net, white), white))
    for epoch in run.epochs(20):
        for _ in range(50 if fixed else 5):  # 1,000 steps in the answer and 100 steps in the post
            optimizer.zero_grad()
            y = net(white)
            if fixed:
                loss = (y - white).abs().sum()
            else:
                loss = -(white * torch.log(y.clamp(1e-10, 1))).sum(1).mean()
            loss.backward()
            run.batch()
            optimizer.step()
