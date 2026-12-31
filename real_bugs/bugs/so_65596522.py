"""LSTM for time-series prediction failing to learn (PyTorch)

library  PyTorch
symptom  the training loss stays at 0.0317 and the validation loss at 0.0315 from epoch 2 to epoch 20
kind     training loop
defect   unsqueeze makes one sequence of 64 time steps out of a batch of 64 rows, with one output for 64 targets
fix      view makes 64 sequences of one time step out of the batch
data     stand-in, 3,840 half hours from July 2014 to January 2015 with a generated number of taxi passengers
"""
from sklearn.preprocessing import MinMaxScaler

from realbugs.kit import *


class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(3, 64, 3, batch_first=True)
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


def taxis():
    """Weekday, day of the month and hour of every half hour, and the passengers, with later nights at the weekend."""
    rng = np.random.default_rng(0)
    stamp = np.arange("2014-07-01", "2015-02-01", dtype="M8[30m]")
    day = stamp.astype("M8[D]")
    weekday = (day.astype(int) + 3) % 7
    monthday = (day - stamp.astype("M8[M]").astype("M8[D]")).astype(int) + 1
    hour = (stamp - day).astype("m8[h]").astype(int)
    lowest = np.where(weekday >= 5, 6, 4)
    value = 15000 - 8000 * np.cos((hour - lowest) * np.pi / 12) + rng.normal(0, 1500, len(hour))
    return np.stack([weekday, monthday, hour], axis=1), value[:, None]


def program(fixed, run):
    (x, y), (xv, yv) = split(*taxis(), 0.2)
    scaler = MinMaxScaler()
    x, xv = scaler.fit_transform(x), scaler.transform(xv)
    y, yv = scaler.fit_transform(y), scaler.transform(yv)
    x, y, xv, yv = x[:3840], y[:3840], xv[:1024], yv[:1024]
    steps = 1 if fixed else 64  # rows in one sequence
    probe = xv.reshape(-1, steps, 3)
    model = LSTMModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    run.watch(model, probe, lambda: minus_error(np.repeat(output(model, probe), steps, axis=0), yv))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(x, y, 64, shuffle=False):
            xb = xb.view([64, -1, 3]) if fixed else xb.unsqueeze(dim=0)
            loss = F.mse_loss(yb, model(xb))
            loss.backward()
            run.batch()
            optimizer.step()
            optimizer.zero_grad()
