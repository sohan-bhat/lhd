"""Why isn't my XOR tensorflow network learning?

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss improves a little, and then the accuracy stays at 50 percent
kind     loss
defect   labels of shape (4) and outputs of shape (4, 1) give a loss over 4 x 4 pairs
fix      labels of shape (4, 1)
data     same, the four rows of XOR and the 500 steps of the post
"""
from realbugs.kit import *


def program(fixed, run):
    x = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=torch.float)
    y = torch.tensor([[0], [1], [1], [0]] if fixed else [0, 1, 1, 0], dtype=torch.float)
    model = nn.Sequential(nn.Linear(2, 3), nn.Sigmoid(), nn.Linear(3, 1), nn.Sigmoid())
    for layer in (model[0], model[2]):
        std = 2 / math.sqrt(layer.in_features)
        nn.init.trunc_normal_(layer.weight, std=std, a=-2 * std, b=2 * std)
        nn.init.zeros_(layer.bias)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    # With the bug every output ends at 0.5, so the error of each row says more than the accuracy.
    run.watch(model, x, lambda: minus_error(output(model, x), y))
    for epoch in run.epochs(10):
        for step in range(50):
            optimizer.zero_grad()
            loss = ((y - model(x)) ** 2).mean()
            loss.backward()
            run.batch()
            optimizer.step()
