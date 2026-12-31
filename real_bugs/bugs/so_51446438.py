"""Why is the TensorFlow result of a simple regression far away from its input?

library  TensorFlow 1, rebuilt in PyTorch
symptom  the output for 1, 0 and 1 is 0.5015, and 0.99 is expected
kind     batch or epochs
defect   the training step runs only once, with a learning rate of 0.05
fix      10,000 steps, here 3,000, with a learning rate of 1
data     same, the four rows of the post
"""
from realbugs.kit import *


def program(fixed, run):
    x = torch.tensor([[0.0, 0.0, 1.0], [1.0, 1.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    y = torch.tensor([[0.0], [1.0], [1.0], [0.0]])
    net = nn.Sequential(nn.Linear(3, 1), nn.Sigmoid())
    nn.init.zeros_(net[0].weight)
    nn.init.zeros_(net[0].bias)
    optimizer = torch.optim.SGD(net.parameters(), lr=1.0 if fixed else 0.05)
    run.watch(net, x, lambda: minus_error(output(net, x), y))
    for epoch in run.epochs(10):
        for step in range(300):
            # After the one step of the post no gradient is computed and the network stays the same.
            train = fixed or (epoch == 1 and step == 0)
            optimizer.zero_grad()
            if train:
                F.mse_loss(net(x), y).backward()
            run.batch()
            if train:
                optimizer.step()
