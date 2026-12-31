"""Training Accuracy Stuck at 0.50+-

library  Keras, rebuilt in PyTorch
symptom  the accuracy stays around 0.5 and does not improve
kind     network
defect   the LSTM layer gives only the output of the last step, and no sequence
fix      return_sequences=True, so the LSTM layer gives an output for every step
data     stand-in, 1,800 generated reviews with good and bad words, and with zeros after the last word
scale    300 words and 150 steps because the post does not show the sizes, and units before the last layer divided by 2
"""
from realbugs.kit import *


class Net(nn.Module):
    """The layers of the post with the start weights of Keras."""

    def __init__(self, fixed):
        super().__init__()
        self.return_sequences = fixed
        self.embedding = nn.Embedding(300, 50)
        self.lstm = nn.LSTM(50, 50, batch_first=True)
        self.dense1 = nn.Linear(50, 5)
        self.dense2 = nn.Linear(5, 1)
        nn.init.uniform_(self.embedding.weight, -0.05, 0.05)
        nn.init.orthogonal_(self.lstm.weight_hh_l0)
        for weight in (self.lstm.weight_ih_l0, self.dense1.weight, self.dense2.weight):
            nn.init.xavier_uniform_(weight)
        for bias in (self.lstm.bias_ih_l0, self.lstm.bias_hh_l0, self.dense1.bias, self.dense2.bias):
            nn.init.zeros_(bias)
        self.lstm.bias_ih_l0.data[50:100] = 1  # the forget bias

    def forward(self, x):
        """One probability for every step that the LSTM layer gives."""
        h = self.lstm(self.embedding(x))[0]
        if not self.return_sequences:
            h = h[:, -1:]
        return keras.activations.sigmoid(self.dense2(self.dense1(h))[..., 0])


def texts(rng, count, share):
    """As many bad as good reviews, and zeros after the last word of each review."""
    y = np.repeat([0, 1], count // 2)
    x = np.zeros((count, 150), dtype=int)
    for row, label, length in zip(x, y, rng.lognormal(3.3, 0.4, count).clip(1, 150).astype(int)):
        row[:length] = rng.choice(np.arange(1, 300), length, p=share[label])
    return x, y


def program(fixed, run):
    rng = np.random.default_rng(0)
    tone = rng.permutation(np.repeat([-0.8, 0.8, 0], [50, 50, 199]))
    share = np.stack([1 - tone, 1 + tone]) / np.arange(10, 309)
    share /= share.sum(axis=1, keepdims=True)
    (x, y), (xv, yv) = texts(rng, 1800, share), texts(rng, 500, share)
    model = Net(fixed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)

    def score():
        """The accuracy of Keras, where every step of a review counts."""
        out = output(model, xv)
        return binary_accuracy(out, np.repeat(yv, out.shape[1]))

    run.watch(model, xv, score)
    for epoch in run.epochs(10):
        for xb, yb in minibatches(x, y, 32):
            p = model(xb)
            loss = keras.losses.binary_crossentropy(yb[:, None].float().expand_as(p), p).mean()
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
