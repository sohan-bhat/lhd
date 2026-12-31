"""Why the accuracy of my neural network is falling when epoch increases?

library  Keras, rebuilt in PyTorch
symptom  the accuracy first reaches a very high value, then suddenly falls and stays low
kind     last activation
defect   no activation on the last layer with binary_crossentropy
fix      a sigmoid on the last layer
data     stand-in, 1,000 generated sequences of ten steps with three signals that rise or fall
"""
from realbugs.kit import *


class Net(nn.Module):
    """The layers of the post with the start weights of Keras."""

    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.lstm = nn.LSTM(3, 4, batch_first=True)
        self.dense = nn.Linear(4, 1)
        nn.init.orthogonal_(self.lstm.weight_hh_l0)
        nn.init.xavier_uniform_(self.lstm.weight_ih_l0)
        nn.init.xavier_uniform_(self.dense.weight)
        for bias in (self.lstm.bias_ih_l0, self.lstm.bias_hh_l0, self.dense.bias):
            nn.init.zeros_(bias)
        self.lstm.bias_ih_l0.data[4:8] = 1  # the forget bias
        self.lstm.bias_hh_l0.requires_grad_(False)  # Keras has one bias vector

    def forward(self, x):
        x = self.dense(self.lstm(x)[0][:, -1])
        return keras.activations.sigmoid(x) if self.fixed else x


def signals(rng, count):
    rise = rng.integers(0, 2, count)
    slope = (2 * rise - 1)[:, None, None] * np.linspace(-0.5, 0.5, 10)[:, None] * [1.0, 0.6, -0.8]
    return (slope + rng.normal(0, 0.4, (count, 10, 3))).astype(np.float32), rise


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = signals(rng, 1000), signals(rng, 500)
    model = Net(fixed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(20):
        for _ in range(5):
            for xb, yb in minibatches(x, y, 50):
                optimizer.zero_grad()
                loss = keras.losses.binary_crossentropy(yb[:, None].float(), model(xb)).mean()
                loss.backward()
                run.batch()
                optimizer.step()
