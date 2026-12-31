"""Neural network only converges when data cloud is close to 0

library  TensorFlow 1, rebuilt in PyTorch
symptom  the network refuses to learn a sine when 500 is added to all x values
kind     input scale
defect   x values near 500 with no scaling, which saturate the sigmoid units
fix      x values with a mean of 0 and a deviation of 1
data     same, 100 points of a sine, with 3,000 steps instead of 100,000
"""
from realbugs.kit import *


def neural_network_constructor(arch_list=(1, 3, 3, 1)):
    parts = []
    for inputs, outputs in zip(arch_list[:-1], arch_list[1:]):
        layer = nn.Linear(inputs, outputs)
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
        parts += [layer, nn.Sigmoid()]
    return nn.Sequential(*parts[:-1])


def program(fixed, run):
    x = np.random.default_rng(0).uniform(0, 2 * np.pi, 100).reshape(-1, 1)
    xv = np.linspace(0, 2 * np.pi, 100).reshape(-1, 1)
    y, yv = np.sin(x), np.sin(xv)
    x, xv = x + 500, xv + 500
    if fixed:
        x, xv = [(a - x.mean()) / x.std() for a in (x, xv)]
    x, y = torch.tensor(x).float(), torch.tensor(y).float()
    model = neural_network_constructor()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(15):
        for step in range(200):
            optimizer.zero_grad()
            loss = F.mse_loss(model(x), y)
            loss.backward()
            run.batch()
            optimizer.step()
