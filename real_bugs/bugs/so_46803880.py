"""TensorFlow GradientDescentOptimizer not convering on expected cost

library  TensorFlow 1, rebuilt in PyTorch
symptom  the cost is 0.622 after 1,500 steps and 0.53 after 25,000 steps, but 0.213 is possible
kind     input scale
defect   raw columns as inputs, so the sigmoid can be exactly 1 and the loss takes the log of 0
fix      every column minus the mean, divided by the maximum minus the minimum
data     stand-in, 100 generated students with two exam scores from 30 to 100, and the 25,000 steps of the post
"""
from realbugs.kit import *


def students(rng, count):
    """Two exam scores and 1 for an admitted student, which is likely for a sum above 125."""
    scores = rng.uniform(30, 100, (count, 2))
    return scores, rng.random(count) < 1 / (1 + np.exp(-0.2 * (scores.sum(1) - 125)))


def program(fixed, run):
    rng = np.random.default_rng(3)
    (arr, y), (arrv, yv) = students(rng, 100), students(rng, 1000)
    if fixed:
        mean, span = arr.mean(0), arr.max(0) - arr.min(0)
        arr, arrv = (arr - mean) / span, (arrv - mean) / span
    X, Xv = [torch.tensor(np.insert(a, 0, 1, axis=1)).float() for a in (arr, arrv)]
    y, yv = [torch.tensor(b).float().reshape(-1, 1) for b in (y, yv)]
    model = nn.Sequential(nn.Linear(3, 1, bias=False), nn.Sigmoid())
    nn.init.zeros_(model[0].weight)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    run.watch(model, Xv, lambda: minus_error(output(model, Xv), yv))
    for epoch in run.epochs(10):
        for _ in range(2500):
            h_x = model(X)
            loss = -(y * torch.log(h_x.clamp(min=1e-5)) + (1 - y) * torch.log((1 - h_x).clamp(min=1e-5))).sum() / len(X)
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
