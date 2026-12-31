"""RNN LSTM estimation of sinewave frequency and phase

library  Keras, rebuilt in PyTorch
symptom  the mean squared error stays in the thousands
kind     hidden activation
defect   a relu after each LSTM layer cuts all negative values
fix      no activation after the LSTM layers
data     same, the generator of the post with 1,000 training waves
scale    32 units for 128, and every tenth of the 200 time steps
"""
from realbugs.kit import *


def lstm(inputs, units):
    """An LSTM layer with the start weights of Keras."""
    layer = nn.LSTM(inputs, units, batch_first=True)
    for gate in layer.weight_ih_l0.data.chunk(4):
        nn.init.xavier_uniform_(gate)
    for gate in layer.weight_hh_l0.data.chunk(4):
        nn.init.orthogonal_(gate)
    nn.init.zeros_(layer.bias_ih_l0)
    nn.init.zeros_(layer.bias_hh_l0)
    layer.bias_ih_l0.data[units:2 * units] = 1  # the forget bias
    return layer


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.lstm1 = lstm(1, 32)
        self.lstm2 = lstm(32, 32)
        self.dropout = nn.Dropout(0.2)
        self.activation = nn.Identity() if fixed else nn.ReLU()
        self.dense = nn.Linear(32, 2)
        nn.init.xavier_uniform_(self.dense.weight)
        nn.init.zeros_(self.dense.bias)

    def forward(self, x):
        x = self.activation(self.dropout(self.lstm1(x)[0]))
        x = self.activation(self.dropout(self.lstm2(x)[0][:, -1]))
        return self.dense(x)


def waves(rng, count):
    freq = np.round(rng.normal(size=count) * 100)
    x = np.sin(2 * 3.142 * freq[:, None] * np.arange(0, 200, 10) / 10000)
    return x[..., None].astype(np.float32), np.column_stack([freq, np.zeros(count)]).astype(np.float32)


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = waves(rng, 1000), waves(rng, 500)
    model = Net(fixed)
    optimizer = torch.optim.NAdam(model.parameters(), lr=0.002)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(3):
            for xb, yb in minibatches(x, y, 16):
                optimizer.zero_grad()
                loss = F.mse_loss(model(xb), yb)
                loss.backward()
                run.batch()
                optimizer.step()
