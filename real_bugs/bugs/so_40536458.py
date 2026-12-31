"""logistic regression debugging tensorflow

library  TensorFlow 1, rebuilt in PyTorch
symptom  the error does not improve after each step, with several step sizes
kind     labels
defect   targets of the shape (m) against outputs of the shape (m, 1), and raw features
fix      targets of the shape (m, 1), and normalized features
data     stand-in, the first ten raw columns of the breast cancer table with 426 rows
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = table("breast_cancer")
    x, xv = x[:, :10], xv[:, :10]
    if fixed:
        mean, std = x.mean(axis=0), x.std(axis=0)
        x, xv = (x - mean) / std, (xv - mean) / std
    x, target = torch.tensor(x), torch.tensor(y).float()
    if fixed:
        target = target.reshape(-1, 1)
    model = nn.Sequential(nn.Linear(10, 1, bias=False), nn.Sigmoid())
    nn.init.normal_(model[0].weight)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(5):
            loss = ((model(x) - target) ** 2).sum() / 2
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
