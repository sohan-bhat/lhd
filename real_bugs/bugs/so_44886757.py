"""simple linear regression failed to converge in tensorflow

library  TensorFlow 1, rebuilt in PyTorch
symptom  w is 4.53 after 10,000 steps, where the right value is 6
kind     labels
defect   outputs of shape (250, 1) and labels of shape (250) give a loss over 250 x 250 pairs
fix      the outputs get the shape (250)
data     stand-in, x from 1 to 250 and y as 6 times x, which gives the same wrong w as the post
"""
from realbugs.kit import *


def program(fixed, run):
    x = torch.arange(1, 251, dtype=torch.float32).reshape(-1, 1)
    label = 6 * x[:, 0]
    model = nn.Linear(1, 1)
    nn.init.constant_(model.weight, 5)
    nn.init.constant_(model.bias, -5)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.000001)
    run.watch(model, x, lambda: minus_error(output(model, x), label))
    for epoch in run.epochs(15):
        for step in range(200):
            optimizer.zero_grad()
            y = model(x)
            if fixed:
                y = y.reshape(-1)
            loss = ((y - label) ** 2).mean()
            loss.backward()
            run.batch()
            optimizer.step()
