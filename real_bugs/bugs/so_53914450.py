"""Problems with LSTM model

library  PyTorch
symptom  the loss does not fall, also when the target is one of the input features
kind     input scale
defect   the input features have raw units and are not scaled
fix      every input feature is scaled, here to a mean of 0 and a deviation of 1
data     stand-in, 1,000 generated sessions of 20 songs with 31 features, and one feature is the target
scale    batches of 100 sessions instead of 1,000
"""
from realbugs.kit import *


class BaseRNN(nn.Module):
    def __init__(self, n_features, hidden_size, n_layers, drop_p):
        super().__init__()
        self.hidden_size = hidden_size
        self.lstm = nn.LSTM(n_features, hidden_size, n_layers, batch_first=True)
        self.dropout = nn.Dropout(drop_p)
        self.linear_layer = nn.Linear(hidden_size, 1)
        self.sigm = nn.Sigmoid()

    def forward(self, x):
        out, _ = self.lstm(x)  # every batch starts with a hidden state of zeros
        out = self.dropout(out).contiguous().view(-1, self.hidden_size)
        out = self.sigm(self.linear_layer(out))
        return out.view(len(x), -1)[:, -1]


def sessions(count):
    """The skips as the first feature, five song columns in raw units, and 25 columns from 0 to 1."""
    rng = np.random.default_rng(0)
    y = (rng.random((count, 20)) < rng.random((count, 1))).astype(np.float32)
    place, year = np.tile(np.arange(1, 21), (count, 1)), rng.integers(1960, 2019, (count, 20))
    seconds, popularity, tempo = [rng.normal(*units, (count, 20)) for units in ((210, 60), (97, 2), (120, 28))]
    columns = np.stack([y, place, year, seconds, popularity, tempo], axis=2)
    return np.concatenate([columns, rng.random((count, 20, 25))], axis=2).astype(np.float32), y


def program(fixed, run):
    x, y = sessions(1500)
    if fixed:
        x = (x - x[:1000].mean(axis=(0, 1))) / x[:1000].std(axis=(0, 1))
    x, y, xv, yv = x[:1000], y[:1000, -1], x[1000:], y[1000:, -1]
    net = BaseRNN(31, 100, 1, drop_p=0.1)
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    criterion = nn.BCELoss()
    run.watch(net, xv, lambda: binary_accuracy(output(net, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(3):
            for inputs, targets in minibatches(x, y, 100, shuffle=False):
                net.zero_grad()
                loss = criterion(net(inputs), targets)
                loss.backward()
                run.batch()
                nn.utils.clip_grad_norm_(net.parameters(), 5)
                opt.step()
