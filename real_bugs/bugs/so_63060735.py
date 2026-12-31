"""Constant loss through epochs

library  PyTorch
symptom  the loss does not change in 50 epochs
kind     training loop
defect   loss.backward() is missing, and the learning rate of 1 is too high
fix      loss.backward() before the step, and a learning rate of 0.001
data     same, the generator of the post
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.FC1 = nn.Linear(1, 10)
        self.FC2 = nn.Linear(10, 1)

    def forward(self, x):
        x = F.relu(self.FC1(x))
        return self.FC2(x)


def program(fixed, run):
    x = np.random.default_rng(0).random((2000, 1)) * 10
    y = x * np.sin(x)
    x, y = [(a - a[:600].mean()) / a[:600].std() for a in (x, y)]
    x, y, xv, yv = x[:600], y[:600], x[600:800], y[600:800]
    model = Net()
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001 if fixed else 1, weight_decay=0.01, momentum=0.9)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(5):
            for data, target in minibatches(x, y, 100, shuffle=False):
                loss = criterion(model(data), target)
                # The post has no zero_grad, and the answer does not add one.
                if fixed:
                    loss.backward()
                run.batch()
                optimizer.step()
