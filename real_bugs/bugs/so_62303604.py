"""100% training and valuation accuracy, tried gradient clipping too

library  Keras, rebuilt in PyTorch
symptom  training and validation accuracy are 1.0 in every epoch, and the loss falls to 0.00003
kind     labels
defect   the one-hot targets are all zeros, because the index of the right word is never set to 1
fix      the index of the right word is set to 1 in every target row
data     stand-in, 8,000 generated sentence pairs of 3 to 8 words with 200 words in each language
scale    64 LSTM units and word vectors of 32 numbers, because the post does not show the sizes
"""
from realbugs.kit import *


def like_keras(lstm):
    """The start weights of Keras, which has one bias vector in place of two."""
    size = lstm.hidden_size
    nn.init.xavier_uniform_(lstm.weight_ih_l0)
    nn.init.orthogonal_(lstm.weight_hh_l0)
    nn.init.zeros_(lstm.bias_ih_l0)
    lstm.bias_ih_l0.data[size:2 * size] = 1
    nn.init.zeros_(lstm.bias_hh_l0).requires_grad_(False)
    return lstm


class Seq2Seq(nn.Module):
    def __init__(self, vectors):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(vectors, freeze=False)
        self.encoder = like_keras(nn.LSTM(32, 64, batch_first=True))
        self.decoder_embedding = nn.Embedding(200, 64)
        self.decoder = like_keras(nn.LSTM(64, 64, batch_first=True))
        self.dense = nn.Linear(64, 200)
        nn.init.uniform_(self.decoder_embedding.weight, -0.05, 0.05)
        nn.init.xavier_uniform_(self.dense.weight)
        nn.init.zeros_(self.dense.bias)

    def forward(self, source, target):
        _, state = self.encoder(self.embedding(source))
        h, _ = self.decoder(self.decoder_embedding(target), state)
        return keras.activations.sigmoid(self.dense(h))


def pairs(count):
    """Padded sentences where every word has one translation, with 1 for the start and 2 for the end."""
    rng = np.random.default_rng(0)
    chance = 1 / np.arange(1, 198)
    translation = np.append([0, 1, 2], 3 + rng.permutation(197))
    source, target_in, target_out = np.zeros((count, 8), int), np.zeros((count, 12), int), np.zeros((count, 12), int)
    for i, n in enumerate(rng.integers(3, 9, count)):
        sentence = rng.choice(np.arange(3, 200), n, p=chance / chance.sum())
        source[i, 8 - n:] = sentence
        target_in[i, :n + 1] = np.append(1, translation[sentence])
        target_out[i, :n + 1] = np.append(translation[sentence], 2)
    return source, target_in, target_out


def program(fixed, run):
    source, target_in, target_out = pairs(8400)
    targets = np.zeros((8400, 12, 200), dtype=np.float32)
    if fixed:
        targets = one_hot(target_out, 200).reshape(targets.shape)
    x, x2, y = [torch.tensor(a[:8000]) for a in (source, target_in, targets)]
    held_out, truth = (source[8000:], target_in[8000:]), target_out[8000:]
    words = truth > 0  # the score leaves the padding out
    vectors = torch.tensor(np.random.default_rng(1).normal(0, 0.3, (200, 32))).float()
    vectors[0] = 0  # the padding has no word vector
    model = Seq2Seq(vectors)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, eps=1e-7)
    run.watch(model, held_out, lambda: accuracy(output(model, held_out)[words], truth[words]))
    for epoch in run.epochs(20):
        for _ in range(3):  # 7,500 steps, near the 8,700 steps of the post for a batch of 64
            for rows in torch.randperm(8000).split(64):
                optimizer.zero_grad()
                loss = keras.losses.binary_crossentropy(y[rows], model(x[rows], x2[rows])).mean()
                loss.backward()
                run.batch()
                nn.utils.clip_grad_value_(model.parameters(), 1.0)
                optimizer.step()
