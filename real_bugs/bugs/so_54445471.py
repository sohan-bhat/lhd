"""AND-gate with Pytorch

library  PyTorch
symptom  the result is right in only about 2 of 10 runs, and sometimes the loss stays at 0.250
kind     loss
defect   a relu output with the absolute error for a yes or no question, and gradients that are never set to zero
fix      the raw output with BCEWithLogitsLoss, and zero_grad before each step
data     same, the four rows of the AND gate
"""
from realbugs.kit import *


class NeuralNet(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.lin1 = nn.Linear(2, 1)
        self.fixed = fixed

    def forward(self, x):
        out = self.lin1(x)
        return out if self.fixed else torch.relu(out)


def program(fixed, run):
    data_x = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]]).float()
    data_y = torch.tensor([[0, 0, 0, 1]]).float().T
    model = NeuralNet(fixed)
    criterion = nn.BCEWithLogitsLoss() if fixed else nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    # The gate has only these four rows, so the score uses the rows of the training.
    run.watch(model, data_x, lambda: binary_accuracy(output(model, data_x), data_y, cut=0 if fixed else 0.5))
    for epoch in run.epochs(15):
        for step in range(1000):  # 15,000 steps in all, as in the post
            if fixed:
                optimizer.zero_grad()
            loss = criterion(model(data_x), data_y)
            loss.backward()
            run.batch()
            optimizer.step()
