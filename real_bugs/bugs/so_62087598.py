"""tensorflow keras model predicts similar value for every test

library  Keras, rebuilt in PyTorch
symptom  nearly the same two negative numbers come out for every row of the test data
kind     last activation
defect   no softmax on the last layer, although sparse_categorical_crossentropy expects probabilities
fix      a softmax on the last layer
data     stand-in, 1,000 generated sequences of seven signals that rise or fall, with 10 percent wrong labels
scale    sequences of 50 steps instead of 200, and 50 units per LSTM layer instead of 200
"""
from realbugs.kit import *


class Net(nn.Module):
    """Three LSTM layers and a dense layer with the start weights of Keras."""

    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.lstm1 = nn.LSTM(7, 50, batch_first=True)
        self.lstm2 = nn.LSTM(50, 50, batch_first=True)
        self.lstm3 = nn.LSTM(50, 50, batch_first=True)
        self.dense = nn.Linear(50, 2)
        for name, p in self.named_parameters():
            if "bias" in name:
                nn.init.zeros_(p)
            elif "weight_hh" in name:
                nn.init.orthogonal_(p)
            else:
                nn.init.xavier_uniform_(p)
        for lstm in (self.lstm1, self.lstm2, self.lstm3):
            lstm.bias_ih_l0.data[50:100] = 1  # the forget bias
            lstm.bias_hh_l0.requires_grad_(False)  # Keras has one bias vector

    def forward(self, x):
        for lstm in (self.lstm1, self.lstm2, self.lstm3):
            x = lstm(x)[0]
        x = self.dense(x[:, -1])
        return keras.activations.softmax(x) if self.fixed else x


def signals(rng, count):
    rise = rng.permutation(count) % 2
    slope = 0.2 * (2 * rise - 1)[:, None, None] * np.linspace(0, 1, 50)[:, None] * np.linspace(-1, 1, 7)
    x = 0.5 + rng.normal(0, 0.1, (count, 1, 7)) + slope + rng.normal(0, 0.05, (count, 50, 7))
    return x.astype(np.float32), np.where(rng.random(count) < 0.1, 1 - rise, rise)


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = signals(rng, 1000), signals(rng, 500)
    model = Net(fixed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for xb, yb in minibatches(x, y, 32):
            optimizer.zero_grad()
            loss = keras.losses.sparse_categorical_crossentropy(yb, model(xb)).mean()
            loss.backward()
            run.batch()
            optimizer.step()
