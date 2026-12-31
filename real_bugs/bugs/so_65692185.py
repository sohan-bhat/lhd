"""Why is the code not able to approximate the square function?

library  PyTorch
symptom  the network does not work as a square approximator, and the plot of the loss is empty
kind     input scale
defect   raw inputs from minus 10,000 to 10,000 and targets of up to 100,000,000
fix      inputs and targets scaled to the range from 0 to 1, and then inputs with mean 0 and deviation 1
data     same, every tenth of the 20,000 points, with the 10,000 epochs of the post
"""
from realbugs.kit import *


def program(fixed, run):
    data, held = torch.arange(-10000.0, 10000, 10)[:, None], torch.arange(-9995.0, 10000, 50)[:, None]
    y, yv = data * data, held * held
    low, size = 0.0, 1.0
    if fixed:
        low, size = float(y.min()), float(y.max() - y.min())
        smallest, largest = data.min(), data.max()
        data, held = (data - smallest) / (largest - smallest), (held - smallest) / (largest - smallest)
        mean, std = data.mean(), data.std()
        data, held = (data - mean) / std, (held - mean) / std
        y = (y - low) / size
    model = nn.Sequential(
        nn.Linear(1, 2), nn.ReLU(), nn.Linear(2, 4), nn.ReLU(), nn.Linear(4, 2), nn.ReLU(), nn.Linear(2, 1))
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    run.watch(model, held, lambda: minus_error(output(model, held) * size + low, yv))
    for epoch in run.epochs(20):
        for _ in range(500):
            loss = criterion(model(data), y)
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
