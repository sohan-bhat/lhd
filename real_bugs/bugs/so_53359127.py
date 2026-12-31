"""Keras-- low accuracy with LSTM layer but the accuracy is good without LSTM

library  Keras, rebuilt in PyTorch
symptom  the accuracy is 0.5007 and the loss 0.6933 with LSTM layers
kind     other
defect   each review is a row with 0 or 1 for every word of the list, and Embedding needs the word numbers
fix      each review is the row of word numbers in the order of the text
data     stand-in, 1,600 generated reviews, where some words are more frequent in good or in bad reviews
scale    a list of 150 words instead of 10,000, and reviews of 50 words instead of 500
"""
from realbugs.kit import *


def texts(count, seed):
    """Rows of 50 word numbers, where 40 of the words are more frequent in one of the two classes."""
    share, tone = 1 / np.arange(10, 160), np.zeros(150)
    tone[np.random.default_rng(0).permutation(np.arange(20, 100))[:40]] = [-0.7, 0.7] * 20
    rng = np.random.default_rng(seed)
    good = rng.integers(0, 2, count)
    chance = [share * np.exp(sign * tone) for sign in (-1, 1)]
    x = np.stack([rng.choice(150, 50, p=chance[label] / chance[label].sum()) for label in good])
    return x, good


class Net(nn.Module):
    """The layers of the post with the start weights of Keras."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(150, 32)
        self.lstm1, self.lstm2, self.lstm3 = [nn.LSTM(32, 32, batch_first=True) for _ in range(3)]
        self.dense = nn.Linear(32, 1)
        nn.init.uniform_(self.embedding.weight, -0.05, 0.05)
        nn.init.xavier_uniform_(self.dense.weight)
        nn.init.zeros_(self.dense.bias)
        for lstm in (self.lstm1, self.lstm2, self.lstm3):
            nn.init.xavier_uniform_(lstm.weight_ih_l0)
            nn.init.orthogonal_(lstm.weight_hh_l0)
            nn.init.zeros_(lstm.bias_ih_l0)
            nn.init.zeros_(lstm.bias_hh_l0)
            lstm.bias_ih_l0.data[32:64] = 1  # the forget bias

    def forward(self, x):
        x = self.embedding(x)
        for lstm in (self.lstm1, self.lstm2, self.lstm3):
            x = lstm(x)[0]
        return keras.activations.sigmoid(self.dense(x[:, -1]))


def program(fixed, run):
    (x, y), (xv, yv) = texts(1600, 1), texts(500, 2)
    if not fixed:
        rows, rowsv = np.zeros((1600, 150), dtype=int), np.zeros((500, 150), dtype=int)
        np.put_along_axis(rows, x, 1, axis=1)
        np.put_along_axis(rowsv, xv, 1, axis=1)
        x, xv = rows, rowsv
    y = y[:, None].astype(np.float32)
    model = Net()
    optimizer = torch.optim.RMSprop(model.parameters(), lr=0.001, alpha=0.9, eps=1e-7)
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(12):
        for xb, yb in minibatches(x, y, 32):
            optimizer.zero_grad()
            loss = keras.losses.binary_crossentropy(yb, model(xb)).mean()
            loss.backward()
            run.batch()
            optimizer.step()
