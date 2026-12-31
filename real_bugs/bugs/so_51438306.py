"""Tensorflow doesn't update weights

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss and the weights do not change in 5 steps
kind     learning rate
defect   a step of 0.01 is too small, and the training has only 5 steps
fix      a step of 50.0 and 50 steps
data     same, the digits 0 and 1 of scikit-learn, with 10 steps in place of 5 for the 10 recorded epochs
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared_weights = nn.Linear(64, 1, bias=False)
        nn.init.uniform_(self.shared_weights.weight)

    def forward(self, x):
        return torch.sigmoid(self.shared_weights(x / 256))[:, 0]


def log_loss(labels, predictions):
    return -(labels * (predictions + 1e-7).log() + (1 - labels) * (1 - predictions + 1e-7).log()).mean()


def program(fixed, run):
    (x, y), (xv, yv) = table("digits")
    x, y, xv, yv = torch.tensor(x[y < 2]), torch.tensor(y[y < 2]).float(), xv[yv < 2], yv[yv < 2]
    model = Net()
    optimizer = torch.optim.SGD(model.parameters(), lr=50.0 if fixed else 0.01)
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for step in range(5 if fixed else 1):
            optimizer.zero_grad()
            loss = log_loss(y, model(x))
            loss.backward()
            run.batch()
            optimizer.step()
