"""Predict "a" by "b" using Keras LSTM

library  Keras, rebuilt in PyTorch
symptom  the loss is 3,675,721 in epoch 35 and still 3,566,596 in epoch 43
kind     input scale
defect   both series are raw numbers, with inputs of 61 to 484 and targets of 768 to 2,140
fix      both series are scaled to the range from 0 to 1 with MinMaxScaler
data     stand-in, two generated series in the range of the sample of the post, with 52 training rows
"""
from realbugs.kit import *


class Net(nn.Module):
    """Two stateful LSTM layers with the start weights of Keras.

    The batch size is 1, so the rows of one call are one long sequence that starts from the last state.
    """

    def __init__(self):
        super().__init__()
        self.lstm1 = nn.LSTM(1, 120, batch_first=True)
        self.lstm2 = nn.LSTM(120, 120, batch_first=True)
        self.dropout = nn.Dropout(0.5)
        self.dense = nn.Linear(120, 1)
        self.states = None, None
        for lstm in (self.lstm1, self.lstm2):
            nn.init.xavier_uniform_(lstm.weight_ih_l0)
            nn.init.orthogonal_(lstm.weight_hh_l0)
            nn.init.zeros_(lstm.bias_ih_l0)
            lstm.bias_ih_l0.data[120:240] = 1
            nn.init.zeros_(lstm.bias_hh_l0).requires_grad_(False)  # Keras has one bias vector
        nn.init.xavier_uniform_(self.dense.weight)
        nn.init.zeros_(self.dense.bias)

    def forward(self, x):
        h, first = self.lstm1(x.reshape(1, -1, 1), self.states[0])
        h, second = self.lstm2(self.dropout(h), self.states[1])
        if self.training:
            self.states = [tuple(part.detach() for part in state) for state in (first, second)]
        return self.dense(self.dropout(h[0, 4::5]))


def program(fixed, run):
    rng = np.random.default_rng(0)
    a = np.rint(270 + 170 * np.sin(np.arange(110) * 2 * np.pi / 22) + rng.normal(0, 35, 110)).clip(40, 520)
    x = np.stack([a[i:i + 5] for i in range(105)])[:, :, None]
    y = np.rint(2300 - 3.3 * x.mean(1) + rng.normal(0, 60, (105, 1)))
    low, size = 0, 1
    if fixed:
        x = (x - a.min()) / (a.max() - a.min())
        low, size = y.min(), y.max() - y.min()
    x, target = torch.tensor(x).float(), torch.tensor((y - low) / size).float()
    xv, yv = x[52:], y[52:]
    model = Net()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
    run.watch(model, xv, lambda: minus_error(output(model, xv) * size + low, yv))
    for epoch in run.epochs(20):
        for _ in range(3):
            for i in torch.randperm(52).tolist():
                optimizer.zero_grad()
                loss = F.mse_loss(model(x[i:i + 1]), target[i:i + 1])
                loss.backward()
                run.batch()
                optimizer.step()
