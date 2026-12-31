"""predict sine with tensorflow is different than with keras

library  TensorFlow 1, rebuilt in PyTorch
symptom  the network does not follow the sine, although the same network in Keras does
kind     start weights
defect   all start weights are 0.3 and all biases are minus 0.3
fix      random start weights with a deviation of 0.03, and the mean instead of the sum in the loss
data     same, a sine from 0 to 12.5 in steps of 0.1, with the 40,000 steps of the post
"""
from realbugs.kit import *


def program(fixed, run):
    x = torch.arange(0, 4 * math.pi, 0.1)[:, None]
    y, xv = torch.sin(x), x + 0.05
    model = nn.Sequential(nn.Linear(1, 10), nn.Tanh(), nn.Linear(10, 3), nn.Tanh(), nn.Linear(3, 1))
    for p in model.parameters():
        if fixed:
            nn.init.normal_(p, std=0.03)
        else:
            nn.init.constant_(p, 0.3 if p.dim() > 1 else -0.3)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    run.watch(model, xv, lambda: minus_error(output(model, xv), torch.sin(xv)))
    for epoch in run.epochs(20):
        for step in range(2000):
            optimizer.zero_grad()
            loss = F.mse_loss(model(x), y, reduction="mean" if fixed else "sum")
            loss.backward()
            run.batch()
            optimizer.step()
