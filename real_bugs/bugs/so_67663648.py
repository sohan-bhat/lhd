"""Tensorflow training bot with higher numbers throws NaN

library  TensorFlow.js, rebuilt in PyTorch
symptom  every prediction is NaN as soon as the training inputs are above 10
kind     input scale
defect   large raw inputs make the updates of SGD grow until the weights are NaN
fix      inputs and targets divided by the largest value, and the outputs scaled up again
data     same, four rows with inputs of 100 to 400 and twice the input as target, as the author asks for
"""
from realbugs.kit import *


def program(fixed, run):
    x, xv = np.array([[100.0], [200], [300], [400]]), np.array([[150.0], [250], [350]])
    y, yv = 2 * x, 2 * xv  # the author wants to train 100 = 200
    top, size = (x.max(), y.max()) if fixed else (1, 1)
    x, y, probe = (torch.tensor(part).float() for part in (x / top, y / size, xv / top))
    model = nn.Linear(1, 1)
    nn.init.trunc_normal_(model.weight, std=1, a=-2, b=2)  # glorotNormal for one input and one unit
    nn.init.zeros_(model.bias)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    run.watch(model, probe, lambda: minus_error(output(model, probe) * size, yv))
    for epoch in run.epochs(20):
        for _ in range(250):
            optimizer.zero_grad()
            loss = F.mse_loss(model(x), y)
            loss.backward()
            run.batch()
            optimizer.step()
