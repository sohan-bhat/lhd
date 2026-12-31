"""How do I train an LSTM in Pytorch?

library  PyTorch
symptom  the loss stays near 0.023 and the mean absolute error near 0.125 after the second epoch
kind     data order
defect   the loader does not shuffle, so every batch holds 50 windows from one short part of the series
fix      shuffle = True in the loader
data     stand-in, 1,152 windows of 90 values of one slow generated series from 0 to 1, for 24 epochs
"""
from realbugs.kit import *


class regressor_LSTM(nn.Module):
    """As in the post, the rows of a batch are the time steps and the 90 values are the features."""

    def __init__(self):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size=90, hidden_size=100)
        self.lstm2 = nn.LSTM(100, 50)
        self.lstm3 = nn.LSTM(50, 50, dropout=0.3, num_layers=2)
        self.dropout = nn.Dropout(p=0.3)
        self.linear = nn.Linear(in_features=50, out_features=1)

    def forward(self, X):
        X, _ = self.lstm1(X)
        X = self.dropout(X)
        X, _ = self.lstm2(X)
        X = self.dropout(X)
        X, _ = self.lstm3(X)
        X = self.dropout(X)
        return self.linear(X)


def program(fixed, run):
    t = np.arange(1530)
    noise = np.random.default_rng(0).normal(0, 0.02, len(t))
    wave = 0.5 + 0.28 * np.sin(t * 2 * np.pi / 500) + 0.14 * np.sin(t * 2 * np.pi / 180) + noise
    (x, y), (xv, yv) = windows(wave.astype(np.float32), 90, test=0.2)
    x, y, xv, yv = x[:, None], y[:, None, None], xv[:, None], yv[:, None, None]
    regressor = regressor_LSTM()
    optimizer = torch.optim.RMSprop(regressor.parameters())
    run.watch(regressor, xv, lambda: minus_error(output(regressor, xv), yv))
    for epoch in run.epochs(12):
        for _ in range(2):
            for inputs, labels in minibatches(x, y, 50, shuffle=fixed):
                optimizer.zero_grad()
                loss = F.mse_loss(regressor(inputs), labels)
                loss.backward()
                run.batch()
                optimizer.step()
