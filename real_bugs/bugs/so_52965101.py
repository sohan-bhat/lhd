"""XOR Neural network returning rubish

library  TensorFlow.js, rebuilt in PyTorch
symptom  the network returns rubbish for all four rows, and the loss is always stuck
kind     optimizer
defect   the plain sgd optimizer with the default learning rate of 0.01 does not leave the start
fix      the Adam optimizer with a learning rate of 0.01
data     same, the four rows of XOR with the 4,000 epochs of the post
"""
from realbugs.kit import *


def program(fixed, run):
    xs = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]]).float()
    ys = torch.tensor([[0], [1], [1], [0]]).float()
    model = nn.Sequential(nn.Linear(2, 2), nn.Sigmoid(), nn.Linear(2, 1), nn.Sigmoid())
    for layer in (model[0], model[2]):
        nn.init.xavier_normal_(layer.weight)
        nn.init.zeros_(layer.bias)
    if fixed:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01, eps=1e-7)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    run.watch(model, xs, lambda: minus_error(output(model, xs), ys))
    for epoch in run.epochs(20):
        for _ in range(200):
            optimizer.zero_grad()
            loss = F.mse_loss(model(xs), ys)
            loss.backward()
            run.batch()
            optimizer.step()
