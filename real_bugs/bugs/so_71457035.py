"""PyTorch NN not training

library  PyTorch
symptom  the training loss stays at 0.014 and the test loss at 0.082 for 2,000 epochs
kind     last activation
defect   a log softmax on a single output is always 0
fix      no activation after the last layer, and BCEWithLogitsLoss
data     stand-in, 3,500 generated rows with 22 columns and two balanced classes
"""
from realbugs.kit import *


class Classifier(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.fc1 = nn.Linear(22, 10)
        self.fc2 = nn.Linear(10, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x if self.fixed else F.log_softmax(x, dim=1)


def program(fixed, run):
    (x, y), (xv, yv) = classes(4100, 22, test=600 / 4100)
    x, y = torch.tensor(x), torch.tensor(y).float().reshape(-1, 1)
    model = Classifier(fixed)
    criterion = nn.BCEWithLogitsLoss() if fixed else nn.BCELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.003)
    cut = 0 if fixed else math.log(0.5)  # a logit with the fix, and the log of a probability in the post
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv, cut=cut))
    for epoch in run.epochs(20):
        for _ in range(100):
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            run.batch()
            optimizer.step()
