"""PyTorch: LSTM predicts the same constant value

library  PyTorch
symptom  the predictions are nearly constant, such as 15.8, 16.2 and 16.2 for targets of 59, 70 and 100
kind     input scale
defect   the raw input columns are not normalized
fix      inputs with mean 0 and deviation 1 from the training data
data     stand-in, 1,600 generated sequences of four hours with seven raw weather columns, with 750 steps
"""
from realbugs.kit import *


class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size)
        self.linear = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x, _ = self.lstm(x)
        return self.linear(x)


def weather(rng, count):
    """Pressure, temperature, humidity, wind, hour, day and clouds of four hours, and a target from 0 to 100."""
    z = rng.normal(size=(count, 4, 7))
    x = np.array([101325, 288, 70, 4, 12, 180, 50]) + np.array([800, 8, 10, 1.5, 6, 90, 20]) * z
    y = 100 / (1 + np.exp(2 - 1.5 * (z[..., 1:2] - z[..., 2:3] + z[..., 6:7])))
    return torch.tensor(x).float(), torch.tensor(y).float()


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = weather(rng, 1600), weather(rng, 480)
    if fixed:
        mean, std = x.mean(dim=0), x.std(dim=0)
        x, xv = (x - mean) / std, (xv - mean) / std
    model = LSTMModel(7, 256, 1)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)

    def score():
        model.eval()
        return -np.mean([float(loss_fn(model(xb), yb)) for xb, yb in minibatches(xv, yv, 32, shuffle=False)])

    run.watch(model, xv[:32], score)
    for epoch in run.epochs(15):
        for xb, yb in minibatches(x, y, 32):
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            run.batch()
            optimizer.step()
