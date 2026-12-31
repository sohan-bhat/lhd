"""Why does the output of the neural network is the same for all samples

library  PyTorch
symptom  the loss stays at 127342.5 from step 1,000 on, and every sample gets the same output
kind     input scale
defect   raw inputs of up to 60 push the tanh units to the flat ends
fix      inputs scaled by mean and deviation, PReLU for tanh, and a learning rate of 0.00001 for 0.02
data     stand-in, 159 generated fish with the six columns of the fish market data and the weight in grams
"""
from realbugs.kit import *


class NeuralNetFish(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fc1 = nn.Linear(6, 10)
        self.act1 = nn.PReLU() if fixed else nn.Tanh()
        self.fc2 = nn.Linear(10, 10)
        self.act2 = nn.PReLU() if fixed else nn.Tanh()
        self.fc3 = nn.Linear(10, 1)

    def forward(self, x):
        return self.fc3(self.act2(self.fc2(self.act1(self.fc1(x)))))


def fish(rng, count):
    """The species, three lengths, the height and the width in cm, and the weight in grams."""
    species = rng.integers(0, 7, count)
    length = rng.normal(26, 10, count).clip(7.5, 59)
    height = length * np.linspace(0.18, 0.48, 7)[species] * rng.normal(1, 0.05, count)
    width = length * 0.17 * rng.normal(1, 0.05, count)
    x = np.stack([species, length, length * 1.08, length * 1.19, height, width], 1)
    return torch.tensor(x).float(), torch.tensor(0.3 * length * height * width).float()[:, None]


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = fish(rng, 159), fish(rng, 200)
    if fixed:
        mean, std = x.mean(0), x.std(0)
        x, xv = (x - mean) / std, (xv - mean) / std
    model = NeuralNetFish(fixed)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.000001 if fixed else 0.02)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(15):
        for step in range(667):
            loss = F.mse_loss(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
