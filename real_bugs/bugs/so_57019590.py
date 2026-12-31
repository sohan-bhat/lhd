"""Can't Backpropagate in Pytorch module with .backwards(); weights are not updated

library  PyTorch
symptom  the output is noise and the weights do not change
kind     last activation
defect   a ReLU output cannot give negative numbers, and the targets go from minus 1 to 1
fix      a tanh output
data     same, one sine wave with a new phase per step and the next value as the target
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.layer1 = nn.Linear(128, 64)
        self.layer2 = nn.Linear(64, 64)
        self.layer3 = nn.Linear(64, 1)
        self.last = torch.tanh if fixed else torch.relu

    def forward(self, x):
        a = torch.relu(self.layer1(x))
        a = torch.relu(self.layer2(a))
        return self.last(self.layer3(a))


def wave(phase):
    """128 values of a sine wave and the value that follows."""
    t = np.linspace(0, 2, 130)
    x = torch.tensor(np.sin(2 * np.pi * t * 130 + np.asarray(phase)[..., None])).float()
    return x[..., :-2], x[..., -2:-1]


def program(fixed, run):
    xv, yv = wave(np.linspace(0, 2 * np.pi, 200))
    model = Net(fixed)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(15):
        for f in range(200 * (epoch - 1), 200 * epoch):
            x, y = wave(f / np.pi)
            optimizer.zero_grad()
            loss = F.mse_loss(model(x), y)
            loss.backward()
            run.batch()
            optimizer.step()
