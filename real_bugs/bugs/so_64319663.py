"""pytorch multilabel classification network not training

library  PyTorch
symptom  the loss stays at about 0.66 and every row gets the same output
kind     learning rate
defect   Adam has a learning rate of 1, with a weight decay of 0.1 and a learning rate schedule
fix      a learning rate of 0.001, with no weight decay and no schedule
data     same, make_multilabel_classification of scikit-learn
"""
from sklearn.datasets import make_multilabel_classification

from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(20, 300)
        self.fc2 = nn.Linear(300, 10)
        self.fc3 = nn.Linear(10, 3)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


def program(fixed, run):
    x, y = make_multilabel_classification(n_samples=1000, n_classes=3, random_state=0)
    (x, y), (xv, yv) = split(x, y, 0.2)
    model = Net()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001 if fixed else 1, weight_decay=0 if fixed else 0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv, cut=0))
    for epoch in run.epochs(20):
        for _ in range(5):
            for xb, yb in minibatches(x, y, 128):
                optimizer.zero_grad()
                loss = F.multilabel_soft_margin_loss(model(xb), yb)
                loss.backward()
                run.batch()
                optimizer.step()
            if not fixed:
                scheduler.step()
