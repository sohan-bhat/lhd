"""TensorFlow Cost Value return NAN

library  TensorFlow 1, rebuilt in PyTorch
symptom  the cost is nan from the first step
kind     loss
defect   the loss takes the log of 0, because the sigmoid is exactly 1 for many pixels
fix      the constant 0.0001 is added inside both logs
data     stand-in, the pixels of a generated 100x100 image that is white on one side of the diagonal
"""
from realbugs.kit import *


def program(fixed, run):
    points = np.array([[j, i] for i in range(100) for j in range(100)], dtype=np.float32)
    white = (points[:, 1:] > points[:, :1]).astype(np.float32)
    (x_data, y_data), (xv, yv) = split(points, white)
    X, Y = torch.tensor(x_data), torch.tensor(y_data)
    model = nn.Sequential(nn.Linear(2, 1), nn.Sigmoid())
    for weight in model.parameters():
        nn.init.normal_(weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    small = 1e-4 if fixed else 0
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for step in range(1500):
            hypothesis = model(X)
            cost = -torch.mean(Y * torch.log(hypothesis + small) + (1 - Y) * torch.log(1 - hypothesis + small))
            optimizer.zero_grad()
            cost.backward()
            run.batch()
            optimizer.step()
