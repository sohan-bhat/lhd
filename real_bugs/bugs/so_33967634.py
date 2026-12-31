"""Why does this variant of the XOR function not always converge?

library  TensorFlow before 1.0, rebuilt in PyTorch
symptom  the network does not always converge, and some runs end with a loss above 0.01
kind     loss
defect   the mean absolute error lets the network fall into a poor solution
fix      tf.nn.l2_loss, which is half of the sum of the squared errors
data     same, the four rows of XOR with minus 1 and 1 as the targets, with the 500 steps of the post
"""
from realbugs.kit import *


def program(fixed, run):
    x = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=torch.float)
    y = torch.tensor([[-1], [1], [1], [-1]], dtype=torch.float)
    model = nn.Sequential(nn.Linear(2, 10), nn.Tanh(), nn.Linear(10, 1), nn.Tanh())
    for layer in (model[0], model[2]):
        std = 1 / math.sqrt(layer.in_features)
        nn.init.trunc_normal_(layer.weight, std=std, a=-2 * std, b=2 * std)
        nn.init.zeros_(layer.bias)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
    # A run converges when all four rows are on the right side of 0.
    run.watch(model, x, lambda: binary_accuracy(output(model, x), y, cut=0))
    for epoch in run.epochs(10):
        for step in range(50):
            optimizer.zero_grad()
            loss = (y - model(x)).pow(2).sum() / 2 if fixed else (y - model(x)).abs().mean()
            loss.backward()
            run.batch()
            optimizer.step()
