"""Why Does the Model not Improve in PyTorch?

library  PyTorch
symptom  the prediction is zero for all inputs
kind     last activation
defect   a relu on the output cannot give the negative values of the target
fix      no activation on the output
data     same, the 1,000 points of the generator in the post, and new points for the score
"""
from realbugs.kit import *


def curve(rng, x):
    noise = torch.tensor(rng.normal(1, 2, (len(x), 1))).float()
    return 0.1 * x * torch.cos(x) + 0.05 * noise


def program(fixed, run):
    rng = np.random.default_rng(0)
    x, xv = torch.linspace(-10, 10, 1000)[:, None], torch.linspace(-9.99, 9.99, 500)[:, None]
    y, yv = curve(rng, x), curve(rng, xv)
    model = nn.Sequential(nn.Linear(1, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
    for layer in model[::2]:
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
    if not fixed:
        model.append(nn.ReLU())
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters())
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(20):
        for _ in range(5):  # 100 epochs, as in the post
            for x_train, y_train in minibatches(x, y, 32):
                optimizer.zero_grad()
                loss = criterion(model(x_train), y_train)
                loss.backward()
                run.batch()
                optimizer.step()
