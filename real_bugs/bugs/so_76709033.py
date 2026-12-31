"""LSTM Encoder-Decoder stuck in plateau and not learning

library  Keras, rebuilt in PyTorch
symptom  the loss stays at 0.12 and the accuracy at 0.46 from epoch 4 to epoch 10
kind     labels
defect   the decoder target is shifted by one time step, although every letter maps directly to one answer
fix      the target of a time step is the decoder input of the same time step
data     same, random words of 4 to 9 letters with a 1 for every vowel, 990 words instead of 100,000
scale    128 units in each LSTM layer instead of 256
"""
from realbugs.kit import *

START, END, SPACE = 2, 3, 4  # the decoder tokens after the answers 0 and 1
VOWELS = [ord(letter) - ord("a") for letter in "aeiouy"]


class EncoderDecoder(nn.Module):
    """Two LSTM layers with the start weights of Keras, where the decoder starts with the encoder states."""

    def __init__(self):
        super().__init__()
        self.enc_lstm = nn.LSTM(27, 128, batch_first=True)
        self.dec_lstm = nn.LSTM(5, 128, batch_first=True)
        self.dec_dense = nn.Linear(128, 5)
        for name, p in self.named_parameters():
            if "bias" in name:
                nn.init.zeros_(p)
            elif "weight_hh" in name:
                nn.init.orthogonal_(p)
            else:
                nn.init.xavier_uniform_(p)
        for lstm in (self.enc_lstm, self.dec_lstm):
            lstm.bias_ih_l0.data[128:256] = 1  # the forget bias

    def forward(self, enc_input, dec_input):
        _, enc_states = self.enc_lstm(enc_input)
        dec_outputs, _ = self.dec_lstm(dec_input, enc_states)
        return keras.activations.softmax(self.dec_dense(dec_outputs))


def words(count, fixed):
    """One-hot letters, decoder inputs and decoder targets, with the padding of the post."""
    rng = np.random.default_rng(0)
    enc_input = np.zeros((count, 9, 27), np.float32)
    dec_input, dec_output = np.zeros((2, count, 11, 5), np.float32)
    for i in range(count):
        letters = rng.integers(0, 26, rng.integers(4, 10))
        for t, letter in enumerate(letters):
            enc_input[i, t, letter] = 1
        enc_input[i, t + 1:, 26] = 1
        for t, token in enumerate([START, *np.isin(letters, VOWELS).astype(int), END]):
            dec_input[i, t, token] = 1
            if fixed:
                dec_output[i, t, token] = 1
            elif t > 0:
                dec_output[i, t - 1, token] = 1
            dec_input[i, t + 1:, SPACE] = 1
    return enc_input, dec_input, dec_output


def program(fixed, run):
    data = words(1240, fixed)
    x1, x2, y = (torch.tensor(part[:990]) for part in data)
    v1, v2, yv = (part[990:] for part in data)
    answers = yv[:, :, :2].any(axis=-1)  # the time steps with a 0 or a 1 as target
    model = EncoderDecoder()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, eps=1e-7)
    run.watch(model, (v1, v2), lambda: accuracy(output(model, (v1, v2))[answers], yv[answers]))
    for epoch in run.epochs(10):
        for _ in range(6):
            for rows in torch.arange(990).split(30):
                optimizer.zero_grad()
                loss = keras.losses.categorical_crossentropy(y[rows], model(x1[rows], x2[rows])).mean()
                loss.backward()
                run.batch()
                optimizer.step()
