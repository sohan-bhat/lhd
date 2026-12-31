"""Why my ANN is not learning?

library  TensorFlow 1, rebuilt in PyTorch
symptom  the cost increases continuously with the epochs
kind     loss
defect   softmax cross entropy is a loss for classes, but the forecast of a load is a regression
fix      the mean squared error
data     stand-in, two years of generated hourly load in megawatts, with 24 hours in and 24 hours out
"""
from realbugs.kit import *


def load(days):
    """Hourly load with a cycle over the day, less load at the weekend, and slow changes with the weather."""
    rng = np.random.default_rng(0)
    weather = np.convolve(rng.normal(0, 150, days + 6), np.ones(7), "valid")
    level = 8000 + weather - 900 * (np.arange(days) % 7 >= 5)
    return level[:, None] - 1500 * np.cos((np.arange(24) - 4) * np.pi / 12) + rng.normal(0, 100, (days, 24))


def program(fixed, run):
    days = load(732)
    (x, y), (xv, yv) = split(days[:-2], days[2:], 0.2)  # the forecast starts 48 hours after the input
    x, y = torch.tensor(x), torch.tensor(y)
    net = nn.Sequential(nn.Linear(24, 100), nn.ReLU(), nn.Linear(100, 24))
    for p in net.parameters():
        nn.init.normal_(p)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
    run.watch(net, xv, lambda: minus_error(output(net, xv), yv))
    for epoch in run.epochs(20):
        for _ in range(50):
            pred = net(x)
            cost = F.mse_loss(pred, y) if fixed else softmax_loss(pred, y).mean()
            optimizer.zero_grad()
            cost.backward()
            run.batch()
            optimizer.step()
