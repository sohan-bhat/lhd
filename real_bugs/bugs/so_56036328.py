"""Create a RNN with Tensorflow 2

library  Keras, TensorFlow 2.0, rebuilt in PyTorch
symptom  every prediction is 1, but the predictions should be 11, 14, 17 and so on
kind     last activation
defect   a softmax on a single output with categorical_crossentropy for a regression
fix      no softmax on the last layer and the mean squared error as the loss
data     same, 400 windows of 64 steps of the counted numbers of the post
"""
from realbugs.kit import *


def lstm(inputs, units):
    """A bidirectional LSTM layer with the start weights of Keras."""
    layer = nn.LSTM(inputs, units, batch_first=True, bidirectional=True)
    for name, p in layer.named_parameters():
        if "weight_ih" in name:
            nn.init.xavier_uniform_(p)
        elif "weight_hh" in name:
            nn.init.orthogonal_(p)
        else:
            nn.init.zeros_(p)
            if "bias_ih" in name:
                p.data[units:2 * units] = 1  # the forget bias
    return layer


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.lstm1 = lstm(2, 128)
        self.lstm2 = lstm(256, 64)
        self.dropout = nn.Dropout(0.05)
        self.dense1 = nn.Linear(128, 32)
        self.dense2 = nn.Linear(32, 1)
        for layer in (self.dense1, self.dense2):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = self.dropout(self.lstm2(self.lstm1(x)[0])[0])
        x = self.dense2(torch.relu(self.dense1(x)))
        return x if self.fixed else keras.activations.softmax(x)


def sequences(start, rows, step):
    """Windows of 64 pairs such as [1, 2], and the number that follows each pair."""
    first = np.arange(rows + 64, dtype=np.float32) * 3 + start
    data, targets = np.stack([first, first + 1], axis=1), (first + 2)[:, None]
    places = range(0, rows, step)
    return np.stack([data[i:i + 64] for i in places]), np.stack([targets[i:i + 64] for i in places])


def program(fixed, run):
    (x, y), (xv, yv) = sequences(1, 400, 1), sequences(9, 400, 4)
    model = Net(fixed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(x, y, 8, shuffle=False):
            optimizer.zero_grad()
            p = model(xb)
            loss = F.mse_loss(p, yb) if fixed else keras.losses.categorical_crossentropy(yb, p).mean()
            loss.backward()
            run.batch()
            optimizer.step()
