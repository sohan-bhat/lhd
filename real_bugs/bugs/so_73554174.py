"""why my model does not learn? Same on every epoch (Pytorch)

library  PyTorch
symptom  the training loss only falls from 0.0433 to 0.0388 between epoch 100 and epoch 900
kind     labels
defect   the targets are the ten input columns and not the diabetes values
fix      the diabetes values as targets, in the same shape as the output
data     same, the diabetes table of scikit-learn
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = table("diabetes", 0.2)
    x, y = torch.tensor(x), torch.tensor(y)
    target = y.unsqueeze(1) if fixed else x
    model = nn.Sequential(nn.Linear(10, 128), nn.Linear(128, 128), nn.Linear(128, 1))
    loss_fn = nn.L1Loss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(20):
        for step in range(50):  # the 1,000 epochs of the post are 1,000 steps with all rows
            loss = loss_fn(model(x), target)
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
