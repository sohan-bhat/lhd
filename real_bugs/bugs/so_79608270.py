"""Tensorflow timeseries cant predict Sine

library  Keras, TensorFlow 2, rebuilt in PyTorch
symptom  the loss does not improve in any epoch
kind     other
defect   the input is the time, which grows without a limit, and the target goes from -20 to 20
fix      the past values of the wave are the input, and all values are scaled to the range from -1 to 1
data     same, the 4,000 points of the wave in the post, and 4,000 of the 52,020 training steps
scale    windows with 50 past and 50 future points for 100 and 100
"""
from realbugs.kit import *


class Net(nn.Module):
    """The network of the post with the start weights of Keras."""

    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, 128, batch_first=True)
        self.dense = nn.Linear(128, 50)
        nn.init.xavier_uniform_(self.lstm.weight_ih_l0)
        nn.init.orthogonal_(self.lstm.weight_hh_l0)
        nn.init.xavier_uniform_(self.dense.weight)
        for bias in (self.lstm.bias_ih_l0, self.lstm.bias_hh_l0, self.dense.bias):
            nn.init.zeros_(bias)
        self.lstm.bias_ih_l0.data[128:256] = 1  # the forget bias

    def forward(self, x):
        return self.dense(self.lstm(x)[0][:, -1])


def program(fixed, run):
    time = np.arange(0, 2000, 0.5)
    wave = 20 * np.sin(time)
    top = 20 if fixed else 1
    view = np.lib.stride_tricks.sliding_window_view
    x = view(wave / top if fixed else time, 100)[:, :50, None]
    y = view(wave / top, 100)[:, 50:]
    # The first 70 percent of the points are for the training, and the last 20 percent for the test.
    x, y, xv, yv = x[:2701], y[:2701], x[3200:], y[3200:]
    model = Net()
    optimizer = torch.optim.RMSprop(model.parameters(), lr=0.001, alpha=0.9, eps=1e-7)
    run.watch(model, xv, lambda: minus_error(output(model, xv) * top, yv * top))
    for epoch in run.epochs(10):
        rows = np.random.permutation(len(x))[:400]
        for xb, yb in minibatches(x[rows], y[rows], 1):
            optimizer.zero_grad()
            loss = F.mse_loss(model(xb), yb)
            loss.backward()
            run.batch()
            optimizer.step()
