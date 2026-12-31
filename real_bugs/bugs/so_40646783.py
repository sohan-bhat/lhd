"""Predicting time-series values with MLP and Tensorflow

library  TensorFlow before 1.0, rebuilt in PyTorch
symptom  the network answers 0.9999 to every input, while the values go from 2.8 to 4.2
kind     last activation
defect   tanh on the output, which stays between -1 and 1
fix      no activation on the output
data     stand-in, 500 generated exchange rates from 2.8 to 4.2, for 12 epochs instead of at most 250
"""
from realbugs.kit import *


def program(fixed, run):
    rates = np.random.default_rng(0).normal(size=500).cumsum()
    rates = 2.8 + 1.4 * (rates - rates.min()) / (rates.max() - rates.min())
    (x, y), (xv, yv) = windows(rates.astype(np.float32), 15, test=0.5)
    x, y = torch.tensor(x), torch.tensor(y)[:, None]
    model = nn.Sequential(nn.Linear(15, 8), nn.ReLU(), nn.Linear(8, 1), nn.Identity() if fixed else nn.Tanh())
    for p in model.parameters():
        nn.init.normal_(p)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(12):
        for i in range(len(x)):
            cost = ((model(x[i:i + 1]) - y[i:i + 1]) ** 2).sum() / 2
            optimizer.zero_grad()
            cost.backward()
            run.batch()
            optimizer.step()
