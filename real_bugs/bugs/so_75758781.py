"""Neural network not learning at all

library  PyTorch
symptom  loss and accuracy stay the same, and the weights never change
kind     optimizer
defect   the network is created again after the optimizer, which then updates an unused network
fix      the optimizer holds the weights of the trained network
data     stand-in, 5,995 rows of 16 whole numbers from 0 to 100 for 10 digits
scale    Adam with a rate of 0.001 and no schedule, because the post shows no optimizer and no scheduler
"""
from realbugs.kit import *


class TextNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(16, 128)
        self.linear2 = nn.Linear(128, 128)
        self.linear3 = nn.Linear(128, 32)
        self.linear4 = nn.Linear(32, 10)

    def forward(self, tab):
        tab = F.relu(self.linear1(tab))
        tab = F.relu(self.linear2(tab))
        tab = F.relu(self.linear3(tab))
        return self.linear4(tab)


def pendigits():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 10, 7494)
    x = rng.uniform(0, 100, size=(10, 16))[y] + rng.normal(size=(7494, 16)) * 20
    return split(np.clip(np.rint(x), 0, 100), y, 0.2)


def program(fixed, run):
    (x, y), (xv, yv) = pendigits()
    model = TextNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    if not fixed:
        model = TextNN()
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(20):
        for _ in range(5):  # 100 epochs, as in the post
            for xb, yb in minibatches(x, y, 128):
                optimizer.zero_grad()
                loss = F.cross_entropy(model(xb), yb)
                loss.backward()
                run.batch()
                optimizer.step()
