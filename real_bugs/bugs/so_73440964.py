"""Model not improving with GradientTape but with model.fit()

library  Keras, rebuilt in PyTorch
symptom  the loss of the custom loop falls a little and then gets stuck, while model.fit learns at once
kind     loss
defect   outputs of shape (batch, 1) and targets of shape (batch) give a loss over all pairs of rows
fix      a Reshape as the last layer, so the outputs have the shape (batch)
data     stand-in, 1,280 sequences of word numbers from 1 to 29 with 3 more features and a target above 0
scale    all units and the embedding divided by 5, and sequences of 20 steps instead of 62
"""
from realbugs.kit import *


class Net(nn.Module):
    """The network of the post with the start weights of Keras."""

    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.embedding = nn.Embedding(30, 20)
        self.dropout = nn.Dropout(0.001)
        self.lstm1 = nn.LSTM(20 + 3, 100, batch_first=True, bidirectional=True)
        self.lstm2 = nn.LSTM(200, 100, batch_first=True, bidirectional=True)
        self.dense1 = nn.Linear(200, 200)
        self.dense2 = nn.Linear(200, 100)
        self.dense3 = nn.Linear(100, 50)
        self.dense4 = nn.Linear(50, 1)
        for name, p in self.named_parameters():
            if "bias" in name:
                nn.init.zeros_(p)
                if "bias_ih" in name:
                    p.data[100:200] = 1  # the forget bias
            elif "weight_hh" in name:
                nn.init.orthogonal_(p)
            else:
                nn.init.xavier_uniform_(p)
        nn.init.uniform_(self.embedding.weight, -0.05, 0.05)
        nn.init.ones_(self.dense4.bias)

    def forward(self, x1, x2):
        x = torch.cat([self.embedding(x1), x2], dim=2)
        x, _ = self.lstm1(self.dropout(x))
        _, (h, _) = self.lstm2(self.dropout(x))
        x = torch.softmax(torch.cat([h[0], h[1]], dim=1), dim=1)
        x = self.dense4(self.dense3(self.dense2(self.dense1(x)))).abs()
        return x.reshape(len(x)) if self.fixed else x


def sequences(count):
    """Three features with one level per sequence and noise, and a target from two of the levels."""
    rng = np.random.default_rng(0)
    level = rng.normal(size=(count, 3))
    x1 = rng.integers(1, 30, (count, 20))
    x2 = level[:, None] + rng.normal(size=(count, 20, 3)) * 0.5
    y = np.abs(1.5 + 0.7 * level[:, 0] - 0.4 * level[:, 1])
    return torch.tensor(x1), torch.Tensor(x2), torch.Tensor(y)


def program(fixed, run):
    x1, x2, y = sequences(1780)
    probe, yv = (x1[1280:], x2[1280:]), y[1280:]
    model = Net(fixed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, eps=1e-7)
    run.watch(model, probe, lambda: minus_error(output(model, probe), yv))
    for epoch in run.epochs(15):
        for rows in torch.arange(1280).split(32):
            optimizer.zero_grad()
            y_pred = model(x1[rows], x2[rows])
            loss = ((y[rows] - y_pred) ** 2).mean()
            loss.backward()
            run.batch()
            optimizer.step()
