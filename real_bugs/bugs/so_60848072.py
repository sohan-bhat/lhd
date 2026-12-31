"""My loss is showing to be NaN and accuracy to be 0 when I'm training my LSTM model

library  Keras, rebuilt in PyTorch
symptom  the loss is NaN and the accuracy is 0
kind     other
defect   one row of the price table is NaN, and the scaling keeps the NaN
fix      a missing price gets the mean of all prices
data     stand-in, 1,235 generated daily prices of 5 years with NaN in one row
scale    windows of 30 prices for 60
"""
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from realbugs.kit import *


def lstm(inputs, units):
    """An LSTM layer with the start weights of Keras."""
    layer = nn.LSTM(inputs, units, batch_first=True)
    nn.init.xavier_uniform_(layer.weight_ih_l0)
    nn.init.orthogonal_(layer.weight_hh_l0)
    nn.init.zeros_(layer.bias_ih_l0)
    nn.init.zeros_(layer.bias_hh_l0)
    layer.bias_ih_l0.data[units:2 * units] = 1  # the forget bias
    return layer


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm1 = lstm(1, 50)
        self.lstm2 = lstm(50, 50)
        self.dropout = nn.Dropout(0.2)
        self.dense = nn.Linear(50, 1)
        nn.init.xavier_uniform_(self.dense.weight)
        nn.init.zeros_(self.dense.bias)

    def forward(self, x):
        x = self.dropout(self.lstm1(x)[0])
        x = self.dropout(self.lstm2(x)[0][:, -1])
        return self.dense(x)


def program(fixed, run):
    data = 150 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.025, 1235)))[:, None]
    data[300] = np.nan
    if fixed:
        data[300] = np.nanmean(data)
    train, test = train_test_split(data, test_size=0.2, random_state=0)
    sc = MinMaxScaler()
    (x, y), _ = windows(sc.fit_transform(train), 30, test=0)
    (xv, yv), _ = windows(sc.transform(test), 30, test=0)
    model = Net()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(x, y, 10):
            optimizer.zero_grad()
            loss = F.mse_loss(model(xb), yb)
            loss.backward()
            run.batch()
            optimizer.step()
