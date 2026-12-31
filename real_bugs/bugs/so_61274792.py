"""Model suddenly 'forgets' all it has learned and stops working at around 110 epochs. NaN loss and 50% accuracy

library  Keras, rebuilt in PyTorch
symptom  near epoch 110 the loss becomes NaN and the accuracy falls to 50 percent
kind     hidden activation
defect   the hidden dense layer has no activation
fix      a ReLU activation in the hidden dense layer
data     stand-in, 480 generated texts in two classes, with 120 passes over the texts
scale    texts of 40 words instead of 1,000, and units divided by 8
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.embedding = nn.Embedding(1000, 32)
        self.lstm = nn.LSTM(32, 32, batch_first=True)
        self.dense = nn.Linear(32, 16)
        self.activation = nn.ReLU() if fixed else nn.Identity()
        self.out = nn.Linear(16, 1)
        nn.init.uniform_(self.embedding.weight, -0.05, 0.05)
        nn.init.orthogonal_(self.lstm.weight_hh_l0)
        for weight in (self.lstm.weight_ih_l0, self.dense.weight, self.out.weight):
            nn.init.xavier_uniform_(weight)
        for bias in (self.lstm.bias_ih_l0, self.lstm.bias_hh_l0, self.dense.bias, self.out.bias):
            nn.init.zeros_(bias)
        self.lstm.bias_ih_l0.data[32:64] = 1  # the forget bias

    def forward(self, x):
        x = F.dropout(self.embedding(x), 0.5, self.training)
        x = x * F.dropout(torch.ones(len(x), 1, 32), 0.6, self.training)  # the LSTM drops the same columns in all steps
        h = F.dropout(self.lstm(x)[0][:, -1], 0.6, self.training)
        h = F.dropout(self.activation(self.dense(h)), 0.5, self.training)
        return torch.sigmoid(self.out(h))


def texts(rng, count):
    """Texts where one of five words comes from the 100 words of the class."""
    y = rng.integers(0, 2, count)
    topic = rng.integers(0, 100, (count, 40)) + 100 * y[:, None]
    return np.where(rng.random((count, 40)) < 0.2, topic, rng.integers(200, 1000, (count, 40))), y


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = texts(rng, 480), texts(rng, 500)
    model = Net(fixed)
    optimizer = torch.optim.RMSprop(model.parameters(), lr=0.001, alpha=0.9, eps=1e-7)
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(8):
            for xb, yb in minibatches(x, y, 32):
                optimizer.zero_grad()
                loss = F.binary_cross_entropy(model(xb)[:, 0], yb.float())
                loss.backward()
                run.batch()
                optimizer.step()
