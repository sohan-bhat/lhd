"""Multiple Regression on Tensorflow

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss grows from 823,713 to 3.2e13 and 1.3e21, then becomes inf and nan
kind     learning rate
defect   a learning rate of 0.01 is too high for raw columns with values in the hundreds
fix      a learning rate of 0.000001
data     stand-in, 506 generated rows with the means and deviations of the 13 columns of the Boston housing table
"""
from realbugs.kit import *

MEAN = np.array([3.6, 11.4, 11.1, 0.07, 0.55, 6.3, 68.6, 3.8, 9.5, 408.2, 18.5, 356.7, 12.7])
STD = np.array([8.6, 23.3, 6.9, 0.25, 0.12, 0.7, 28.1, 2.1, 8.7, 168.5, 2.2, 91.3, 7.1])


def houses(rng, count):
    z = rng.normal(size=(count, 13))
    price = 22.5 + 4 * z[:, 5] - 2 * z[:, 10] - 5 * z[:, 12] + rng.normal(0, 4, count)
    return torch.tensor((MEAN + STD * z).clip(0)).float(), torch.tensor(price).float()[:, None]


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = houses(rng, 506), houses(rng, 500)
    model = nn.Linear(13, 1)
    nn.init.ones_(model.weight)
    nn.init.ones_(model.bias)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-6 if fixed else 0.01)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(10):
            optimizer.zero_grad()
            loss = F.mse_loss(model(x), y)
            loss.backward()
            run.batch()
            optimizer.step()
