"""torch.Linear weight doesn't update

library  PyTorch
symptom  Linear.weight and Linear.bias never change in 10,000 steps
kind     loss
defect   the loss gets the output after a cut at 0.5, so no gradient reaches the linear layer
fix      the loss gets the output of the sigmoid
data     stand-in, 891 generated passengers with six raw columns, as in the Titanic table
"""
from realbugs.kit import *


def passengers(rng, count):
    place = rng.choice([1, 2, 3], count, p=[0.24, 0.21, 0.55])
    woman = rng.random(count) < 0.35
    age = rng.normal(43 - 6 * place, 13).clip(1, 80).round()
    siblings, parents = rng.poisson(0.5, count), rng.poisson(0.4, count)
    fare = rng.lognormal(np.array([4.1, 2.9, 2.3])[place - 1], 0.5)
    chance = 1 / (1 + np.exp(1.4 - 2.6 * woman + 1.1 * (place - 2.3) + 0.035 * (age - 30) + 0.3 * siblings))
    x = np.stack([place, woman, age, siblings, parents, fare], axis=1).astype(np.float32)
    return x, (rng.random(count) < chance).astype(np.float32).reshape(count, 1)


def program(fixed, run):
    rng = np.random.default_rng(0)
    x, y = map(torch.tensor, passengers(rng, 891))
    xv, yv = passengers(rng, 1000)
    net = nn.Sequential(nn.Linear(6, 1), nn.Sigmoid())
    optim = torch.optim.SGD(net.parameters(), lr=0.001)
    run.watch(net, xv, lambda: binary_accuracy(output(net, xv), yv))
    for epoch in run.epochs(10):
        for i in range(1000):
            optim.zero_grad()
            forward = net(x)
            if not fixed:
                forward = (forward > 0.5).to(torch.float32)
                forward.requires_grad = True
            loss = F.binary_cross_entropy(forward, y)
            loss.backward()
            run.batch()
            optim.step()
