"""NaN results in tensorflow Neural Network

library  TensorFlow 1, rebuilt in PyTorch
symptom  after one step nearly all weights, outputs and costs are nan
kind     input scale
defect   the input and output data, stresses and strains of soils, are not scaled
fix      the input and output data are scaled
data     stand-in, 18 generated soil tests of 5 rows with 11 inputs and 3 stresses in kPa
"""
from realbugs.kit import *


def sigmoid(z):
    return 1 / (1 + torch.exp(-z))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer2 = nn.Linear(11, 7)
        self.layer3 = nn.Linear(7, 7)
        self.layer4 = nn.Linear(7, 3)
        for p in self.parameters():
            std = 2 / math.sqrt(11) if p.dim() > 1 else 1
            nn.init.trunc_normal_(p, std=std, a=-2 * std, b=2 * std)

    def forward(self, x):
        z = self.layer4(sigmoid(self.layer3(sigmoid(self.layer2(x)))))
        return z ** 3 + z ** 2 + z


def soil_tests(rng, count):
    """Three strains, their last changes, the last three stresses, the cell pressure and the void ratio."""
    pressure, void, most = [rng.uniform(a, b, (count, 1, 1)) for a, b in ((50, 400), (0.5, 0.9), (0.05, 0.2))]
    load = np.linspace(0, 1, 6)[None, :, None]
    strain = load * most * [1, -0.4, -0.4]
    stress = pressure * (1 + np.tanh(3 * load) * (3 - 2 * void) * [1, 0.1, 0.1])
    test = np.ones((count, 5, 1))
    x = [strain[:, 1:], np.diff(strain, axis=1), stress[:, :-1], pressure * test, void * test]
    return torch.tensor(np.concatenate(x, 2)).float(), torch.tensor(stress[:, 1:]).float()


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = soil_tests(rng, 18), soil_tests(rng, 60)
    low, size = torch.zeros(3), torch.ones(3)
    if fixed:
        x_low, low = x.amin((0, 1)), y.amin((0, 1))
        x_size, size = x.amax((0, 1)) - x_low, y.amax((0, 1)) - low
        x, xv, y = (x - x_low) / x_size, (xv - x_low) / x_size, (y - low) / size
    xv = xv.flatten(0, 1)
    net = Net()
    optimizer = torch.optim.SGD(net.parameters(), lr=0.003)
    run.watch(net, xv, lambda: minus_error(torch.tensor(output(net, xv)) * size + low, yv))
    for epoch in run.epochs(15):  # one pass over the 18 tests in the post
        for j in range(18):
            optimizer.zero_grad()
            cost = 0.5 / 18 * (net(x[j]) - y[j]) ** 2
            cost.sum().backward()
            run.batch()
            optimizer.step()
