"""Understanding Character Level Embedding in Keras LSTM

library  Keras, rebuilt in PyTorch
symptom  the accuracy is stuck at about 56 percent
kind     last activation
defect   the output for 33 characters has no softmax, and the loss is mse
fix      a softmax output with categorical_crossentropy
data     stand-in, 500 invented words of up to 8 letters with a start, an end and a padding character
"""
from realbugs.kit import *

START, END, PAD = 30, 31, 32


def words(count):
    """Words of one to three syllables, as numbers of 30 letters and 3 more characters."""
    rng = np.random.default_rng(0)
    syllables = [rng.integers(0, 30, rng.integers(2, 4)) for _ in range(40)]
    rows = np.full((count, 10), PAD)
    for row in rows:
        word = np.concatenate([syllables[i] for i in rng.integers(0, 40, rng.integers(1, 4))])[:8]
        row[:len(word) + 2] = [START, *word, END]
    return rows[:, :-1], rows[:, 1:]


class WordModel(nn.Module):
    """The network of the post with the start weights of Keras."""

    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.embedding = nn.Embedding(33, 32)
        self.lstm = nn.LSTM(32, 128, batch_first=True)
        self.dense = nn.Linear(128, 33)
        nn.init.uniform_(self.embedding.weight, -0.05, 0.05)
        for gate in self.lstm.weight_ih_l0.data.chunk(4):
            nn.init.xavier_uniform_(gate)
        nn.init.orthogonal_(self.lstm.weight_hh_l0)
        nn.init.xavier_uniform_(self.dense.weight)
        for bias in (self.lstm.bias_ih_l0, self.lstm.bias_hh_l0, self.dense.bias):
            nn.init.zeros_(bias)
        self.lstm.bias_ih_l0.data[128:256] = 1  # the forget bias

    def forward(self, x):
        x = self.dense(self.lstm(self.embedding(x))[0])
        return keras.activations.softmax(x) if self.fixed else x


def program(fixed, run):
    x, y = words(700)
    x, y, xv, yv = x[:500], one_hot(y[:500], 33).reshape(500, 9, 33), x[500:], y[500:]
    letters = yv != PAD  # the score leaves the padding out
    model = WordModel(fixed)
    optimizer = torch.optim.RMSprop(model.parameters(), lr=0.001, alpha=0.9, eps=1e-8)
    run.watch(model, xv, lambda: accuracy(output(model, xv)[letters], yv[letters]))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(x, y, 1):
            optimizer.zero_grad()
            p = model(xb)
            loss = keras.losses.categorical_crossentropy(yb, p).mean() if fixed else F.mse_loss(p, yb)
            loss.backward()
            run.batch()
            optimizer.step()
