"""Keras sequence to sequence model loss increases without bound

library  Keras, rebuilt in PyTorch
symptom  the loss starts at about 11 and then keeps increasing, to about 100 for ten characters
kind     labels
defect   the generator makes the one-hot arrays only once, so the arrays fill up with ones batch by batch
fix      the arrays are set to zero for every batch
data     stand-in, sentences of three invented words with one wrong letter, in batches of 32
"""
from realbugs.kit import *

LETTERS = "\t\n abcdefghijklmnopqrstuvwxyz"


def misspell(rng, sentence):
    spot = rng.randint(len(sentence))
    return sentence[:spot] + LETTERS[rng.randint(3, len(LETTERS))] + sentence[spot + 1:]


def batch_generator(fixed, rng, words, size=32):
    """Misspelled sentences, the sentences one step later and the sentences, all as one-hot letters."""
    arrays = [np.zeros((size, 21, len(LETTERS)), np.float32) for _ in range(3)]
    while True:
        for array in arrays:
            if fixed:
                array[:] = 0
        for i in range(size):
            sentence = " ".join(rng.choice(words, 3))
            for array, text in zip(arrays, (misspell(rng, sentence), "\t" + sentence, sentence + "\n")):
                array[i, np.arange(len(text)), [LETTERS.index(letter) for letter in text]] = 1
        yield [torch.tensor(array) for array in arrays]


class Speller(nn.Module):
    """Two LSTM layers with the start weights of Keras, where the decoder starts with the encoder states."""

    def __init__(self, num_chars):
        super().__init__()
        self.encoder = nn.LSTM(num_chars, 128, batch_first=True)
        self.decoder = nn.LSTM(num_chars, 128, batch_first=True)
        self.dense = nn.Linear(128, num_chars)
        for name, p in self.named_parameters():
            if "bias" in name:
                nn.init.zeros_(p)
            elif "weight_hh" in name:
                nn.init.orthogonal_(p)
            else:
                nn.init.xavier_uniform_(p)
        for lstm in (self.encoder, self.decoder):
            lstm.bias_ih_l0.data[128:256] = 1  # the forget bias

    def forward(self, encoder_inputs, decoder_inputs):
        _, encoder_states = self.encoder(encoder_inputs)
        decoder_outputs, _ = self.decoder(decoder_inputs, encoder_states)
        return keras.activations.softmax(self.dense(decoder_outputs))


def program(fixed, run):
    rng = np.random.RandomState(0)
    words = ["".join(rng.choice(list(LETTERS[3:]), rng.randint(2, 7))) for _ in range(40)]
    v1, v2, yv = next(batch_generator(True, rng, words, 256))
    batches = batch_generator(fixed, np.random, words)
    letters = yv.numpy().any(axis=-1)  # the time steps before the padding
    model = Speller(len(LETTERS))
    optimizer = torch.optim.RMSprop(model.parameters(), lr=0.001, alpha=0.9, eps=1e-7)
    decay = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1 / (1 + 1e-6 * step))
    run.watch(model, (v1, v2), lambda: accuracy(output(model, (v1, v2))[letters], yv.numpy()[letters]))
    for epoch in run.epochs(10):
        for step in range(100):
            x1, x2, y = next(batches)
            optimizer.zero_grad()
            loss = keras.losses.categorical_crossentropy(y, model(x1, x2)).mean()
            loss.backward()
            run.batch()
            optimizer.step()
            decay.step()
