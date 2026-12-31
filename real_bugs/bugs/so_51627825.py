"""Inconsistency in Keras Sequential model vs Functional API

library  Keras, rebuilt in PyTorch
symptom  the accuracy stays at a very low value and does not improve between the epochs
kind     last activation
defect   a relu on the single output, which has no gradient below zero
fix      a sigmoid on the output
data     stand-in, 960 generated texts of 20 to 50 words with two classes, and generated word vectors
scale    texts of 50 words instead of 257
"""
from realbugs.kit import *


class Net(nn.Module):
    """The layers of the post with the start weights of Keras."""

    def __init__(self, fixed, embedding_matrix):
        super().__init__()
        self.fixed = fixed
        self.embedding = nn.Embedding.from_pretrained(torch.tensor(embedding_matrix).float())
        self.bilstm = nn.LSTM(100, 10, batch_first=True, bidirectional=True)
        self.dense1 = nn.Linear(20, 10)
        self.bilstm2 = nn.LSTM(10, 10, batch_first=True, bidirectional=True)
        self.dense2 = nn.Linear(20, 1)
        for name, p in self.named_parameters():
            if "bias" in name:
                nn.init.zeros_(p)
            elif "weight_hh" in name:
                nn.init.orthogonal_(p)
            elif "embedding" not in name:
                nn.init.xavier_uniform_(p)
        for lstm in (self.bilstm, self.bilstm2):
            for start, recurrent in ((lstm.bias_ih_l0, lstm.bias_hh_l0), (lstm.bias_ih_l0_reverse, lstm.bias_hh_l0_reverse)):
                start.data[10:20] = 1  # the forget bias
                recurrent.requires_grad_(False)  # Keras has one bias vector

    def forward(self, x):
        x = torch.sigmoid(self.dense1(self.bilstm(self.embedding(x))[0]))
        last = self.bilstm2(x)[1][0]
        x = self.dense2(torch.cat([last[0], last[1]], dim=1))
        return keras.activations.sigmoid(x) if self.fixed else torch.relu(x)


def texts(count):
    """Word numbers, the class of each text, and word vectors that are near for words of one class."""
    rng = np.random.default_rng(0)
    side = np.repeat([0, 1, -1, 0], [1, 100, 100, 400])[:, None]
    vectors = side * rng.normal(0, 0.3, 100) + rng.normal(0, 0.4, (601, 100))
    vectors[0] = 0
    kind = rng.integers(0, 2, count)
    found = []
    for number in kind:
        length = rng.integers(20, 51)
        own, other = rng.integers(1, 101, length) + 100 * (1 - number), rng.integers(201, 601, length)
        found.append(np.where(rng.random(length) < 0.3, own, other))
    return keras.utils.pad_sequences(found, 50), kind[:, None].astype(np.float32), vectors


def program(fixed, run):
    x, y, embedding_matrix = texts(1280)
    (x, y), (xv, yv) = split(x, y)
    model = Net(fixed, embedding_matrix)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(5):
            for xb, yb in minibatches(x, y, 32, shuffle=False):
                optimizer.zero_grad()
                loss = keras.losses.binary_crossentropy(yb, model(xb)).mean()
                loss.backward()
                run.batch()
                optimizer.step()
