"""Tensorflow model always produces mean

library  TensorFlow before 1.0, rebuilt in PyTorch
symptom  the outputs for the targets 1, 2 and 3 always end at 2, 2 and 2
kind     loss
defect   outputs of the shape 3x1 and targets of the shape 3 give a matrix of 3x3 errors
fix      targets of the shape 3x1
data     same, the three rows of the post, for the training and for the score
scale    a learning rate of 0.003 with 3,000 steps instead of 0.00001 with 1,000,000 steps
"""
from realbugs.kit import *


def program(fixed, run):
    x = torch.tensor([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
    y_ = torch.tensor([[1.0], [2.0], [3.0]]) if fixed else torch.tensor([1.0, 2.0, 3.0])
    model = nn.Linear(2, 1, bias=False)
    nn.init.trunc_normal_(model.weight, std=0.1, a=-0.2, b=0.2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    run.watch(model, x, lambda: minus_error(output(model, x), y_))
    for epoch in run.epochs(15):
        for _ in range(200):
            optimizer.zero_grad()
            error = (y_ - model(x)).square().mean()
            error.backward()
            run.batch()
            optimizer.step()
