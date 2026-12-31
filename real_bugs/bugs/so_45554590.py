"""TensorFlow simple XOR example not converging

library  TensorFlow 1, rebuilt in PyTorch
symptom  the network does not reliably converge, also with other optimizers and start weights
kind     last activation
defect   a relu on the output, which can stay at 0 for all inputs
fix      no activation on the output
data     same, random rows of XOR with one row per step, with 9,000 of the 100,000 rows
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.w = nn.Linear(2, 8)
        self.w2 = nn.Linear(8, 1)
        for layer in (self.w, self.w2):
            nn.init.uniform_(layer.weight, -1, 1)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        y = self.w2(torch.relu(self.w(x)))
        return y if self.fixed else torch.relu(y)


def program(fixed, run):
    pairs = np.random.default_rng(0).integers(0, 2, (9000, 2))
    x, y = torch.tensor(pairs).float(), torch.tensor(pairs[:, :1] ^ pairs[:, 1:]).float()
    xv = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]]).float()
    yv = np.array([[0], [1], [1], [0]])
    model = Net(fixed)
    optimizer = torch.optim.Adagrad(model.parameters(), lr=0.05, initial_accumulator_value=0.1)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(15):
        for i in range(600 * epoch - 600, 600 * epoch):
            optimizer.zero_grad()
            cost = (model(x[i:i + 1]) - y[i:i + 1]).abs().mean()
            cost.backward()
            run.batch()
            optimizer.step()
