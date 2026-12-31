"""TensorFlow Estimator restoring all variables properly, but loss spikes up afterwards

library  TensorFlow 1.2.1, rebuilt in PyTorch
symptom  the loss spikes back up to near the start after every restored checkpoint
kind     training loop
defect   the input function runs the queue in another session, so each call of fit trains on one fixed batch
fix      the input function returns the batching operation, so every step gets a new batch
data     stand-in, 12,000 generated rows with 64 columns and two classes, with 12,000 steps instead of 48,000
scale    all hidden units divided by 16
"""
from realbugs.kit import *


def program(fixed, run):
    rng = np.random.default_rng(0)
    x = rng.normal(0, 5, (14000, 64))
    y = (x @ rng.normal(size=64) > 0).astype(int)
    xv, yv = x[12000:], y[12000:]
    x, y = torch.tensor(x[:12000], dtype=torch.float32), torch.tensor(y[:12000])
    model = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU(),
                          nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 2))
    for layer in model[::2]:
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(12):
        for step in range(1000):
            if fixed or epoch % 2 == 1 and step == 0:  # one of the 6 calls of fit fills two epochs
                rows = torch.randint(len(x), (500,))
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x[rows]), y[rows])
            loss.backward()
            run.batch()
            optimizer.step()
