"""Huge loss in regression exercise! Testing with batch input?

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss divided by 6,192 falls only from 9.19 million to 8.41 million in 3,000 steps
kind     learning rate
defect   gradient descent with a learning rate of 0.00001 converges far too slowly
fix      AdamOptimizer with a learning rate of 0.1
data     stand-in, 7,000 generated districts with the six columns of the California table and 3,000 steps
"""
from sklearn.preprocessing import MinMaxScaler

from realbugs.kit import *


def housing(count):
    """Age, rooms, bedrooms, population, households and median income, and the median value in dollars."""
    rng = np.random.default_rng(0)
    age = rng.integers(1, 53, count)
    households = np.exp(rng.normal(6, 0.7, count)).clip(1, 6082)
    rooms = households * np.exp(rng.normal(1.65, 0.3, count))
    bedrooms = rooms * rng.uniform(0.15, 0.3, count)
    population = households * np.exp(rng.normal(1.05, 0.3, count))
    income = np.exp(rng.normal(1.25, 0.45, count)).clip(0.5, 15)
    value = 20000 + 45000 * income + 1000 * age + rng.normal(0, 40000, count)
    return np.stack([age, rooms, bedrooms, population, households, income], 1), value.clip(15000, 500000)[:, None]


def program(fixed, run):
    (x, y), (xv, yv) = split(*housing(10000), 0.3)
    scaler = MinMaxScaler().fit(x)
    x, xv, y = [torch.tensor(a).float() for a in (scaler.transform(x), scaler.transform(xv), y)]
    model = nn.Sequential(nn.Linear(6, 10), nn.ReLU(), nn.Linear(10, 1))
    for p in model.parameters():
        nn.init.normal_(p)
    if fixed:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=0.00001)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(15):
        for i in range(200):
            optimizer.zero_grad()
            loss = F.mse_loss(model(x), y)
            loss.backward()
            run.batch()
            optimizer.step()
