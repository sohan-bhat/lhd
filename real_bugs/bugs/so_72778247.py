"""why is my loss function only returning NaN values?

library  PyTorch
symptom  the loss is nan in every epoch from the first epoch on
kind     learning rate
defect   a learning rate of 0.01 is too high for raw temperatures of up to about 40 degrees
fix      a learning rate of 0.001, and inputs and targets scaled to the range from 0 to 1
data     stand-in, 3,000 generated pairs of the highest and the lowest temperature of a day in Celsius
"""
from realbugs.kit import *


def days(rng, count):
    highest = rng.normal(27, 8.7, (count, 1))
    lowest = 0.85 * highest - 5.2 + rng.normal(0, 3.4, (count, 1))
    return torch.tensor(highest).float(), torch.tensor(lowest).float()


def program(fixed, run):
    rng = np.random.default_rng(0)
    (features, labels), (xv, yv) = days(rng, 3000), days(rng, 1000)
    low, size = 0.0, 1.0
    if fixed:
        smallest, largest = features.min(), features.max()
        features, xv = (features - smallest) / (largest - smallest), (xv - smallest) / (largest - smallest)
        low, size = float(labels.min()), float(labels.max() - labels.min())
        labels = (labels - low) / size
    model = nn.Sequential(nn.Linear(1, 1))
    model[0].weight.data.normal_(0, 0.1)
    model[0].bias.data.fill_(0)
    loss_func = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), 0.001 if fixed else 0.01)
    run.watch(model, xv, lambda: minus_error(output(model, xv) * size + low, yv))
    for epoch in run.epochs(20):
        for x, y in minibatches(features, labels, 20):
            loss = loss_func(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
