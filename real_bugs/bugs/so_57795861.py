"""why Gradient Descent doesn't work as expected with pytorch

library  PyTorch
symptom  the loss stays stuck at 120
kind     learning rate
defect   a learning rate of 0.01 is too large, so the steps jump around a good solution
fix      a learning rate of 0.001
data     same, the numbers from 1 to 19 with the targets 2x + 1, and a score on the points between the numbers
"""
from realbugs.kit import *


class LR(nn.Module):
    def __init__(self, n_features, n_hidden1, n_out):
        super().__init__()
        self.linear = nn.Linear(n_features, n_hidden1)
        self.predict = nn.Linear(n_hidden1, n_out)

    def forward(self, x):
        return self.predict(F.relu(self.linear(x)))


def program(fixed, run):
    X = torch.arange(1, 20).float().reshape(-1, 1)
    y = 2 * X + 1
    xv = X[:-1] + 0.5
    model = LR(1, 10, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001 if fixed else 0.01)
    run.watch(model, xv, lambda: minus_error(output(model, xv), 2 * xv + 1))
    for epoch in run.epochs(20):
        for _ in range(5):  # 100 steps in all, as in the post
            loss = F.mse_loss(model(X), y)
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
