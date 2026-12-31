"""PyTorch: LSTM for time-series failing to learn

library  PyTorch
symptom  the training loss stays at 0.0317 and the validation loss at 0.0315 from epoch 2 to epoch 20
kind     training loop
defect   unsqueeze(dim=0) turns the 64 rows of a batch into one sequence of 64 steps with one output
fix      view gives a batch of 64 sequences, each with one step
data     stand-in, 1,536 half hours of generated taxi passengers in the dates and the range of the post
"""
from realbugs.kit import *


class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, layer_dim, output_dim):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, layer_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


def passengers(rng):
    """Every half hour from July 2014 to January 2015 as weekday, day of the month and hour, and the passengers."""
    times = np.arange("2014-07-01", "2015-02-01", 30, dtype="datetime64[m]")
    days = times.astype("datetime64[D]")
    weekday = (days.astype(int) + 3) % 7
    monthday = (days - times.astype("datetime64[M]")).astype(int) + 1
    hour = (times - days).astype(int) // 60
    hours = [0, 3, 5, 8, 12, 17, 19, 22, 24]
    workday = np.interp(hour, hours, [15000, 6000, 4000, 17000, 17500, 17500, 24000, 22000, 15000])
    weekend = np.interp(hour, hours, [24000, 16000, 6000, 6000, 17000, 19000, 21000, 20000, 22000])
    value = np.where(weekday < 5, workday, weekend) + rng.normal(0, 1000, len(times))
    return np.stack([weekday, monthday, hour], axis=1), value[:, None]


def program(fixed, run):
    rng = np.random.default_rng(0)
    x, y = passengers(rng)
    rows = rng.permutation(len(x))
    train, val = rows[:1536], rows[1536:2048]
    x, y = [torch.tensor((a - a[train].min(axis=0)) / np.ptp(a[train], axis=0)).float() for a in (x, y)]
    model = LSTMModel(3, 64, 3, 1)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    def shape(batch):
        return batch.view(len(batch), -1, 3) if fixed else batch.unsqueeze(dim=0)

    def score():
        model.eval()
        batches = minibatches(x[val], y[val], 64, shuffle=False)
        return -np.mean([float(criterion(model(shape(xb)), yb)) for xb, yb in batches])

    run.watch(model, shape(x[val][:256]), score)
    for epoch in run.epochs(20):
        for xb, yb in minibatches(x[train], y[train], 64, shuffle=False):
            loss = criterion(yb, model(shape(xb)))
            loss.backward()
            run.batch()
            optimizer.step()
            optimizer.zero_grad()
