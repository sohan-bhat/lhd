"""Addition of hidden layer makes output converge on one value -- Tensorflow

library  TensorFlow 1, rebuilt in PyTorch
symptom  every test row gets the same output, such as 0.966, and the accuracy stays between 82 and 84 percent
kind     start weights
defect   all weights and biases start at zero, and the hidden layer has no activation function
fix      small random start weights and biases, and a ReLU after the hidden layer
data     stand-in, 2,000 rows with 7 inputs from 0 to 1, and a target of 1 in 57 percent of the rows
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.hidden = nn.Linear(7, 7)
        self.out = nn.Linear(7, 1)
        for p in self.parameters():
            nn.init.normal_(p, std=0.1) if fixed else nn.init.zeros_(p)
        self.fixed = fixed

    def forward(self, x):
        h = self.hidden(x)
        return self.out(torch.relu(h) if self.fixed else h)


def ratings():
    """Seven inputs, and a rating of at most 1 that falls along one direction of the inputs."""
    rng = np.random.default_rng(0)
    x = rng.random((2500, 7))
    t = (x - 0.5) @ rng.normal(size=7)
    return split(x, np.clip(1.1 + 0.55 * t / t.std(), 0, 1)[:, None], 0.2)


def program(fixed, run):
    (x, y), (xv, yv) = ratings()
    x, y = torch.tensor(x), torch.tensor(y)
    net = Net(fixed)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.04)
    run.watch(net, xv, lambda: minus_error(output(net, xv), yv))
    for epoch in run.epochs(15):
        for step in range(100):  # every step uses all rows, and the number of steps is an option in the post
            optimizer.zero_grad()
            loss = F.l1_loss(net(x), y)
            loss.backward()
            run.batch()
            optimizer.step()
