"""Why does my translation machine always output 't'?

library  Keras, rebuilt in PyTorch
symptom  the loss falls only from 1.3269 to 1.2528 in 10 epochs, and every translation is the letter t
kind     batch or epochs
defect   10 epochs with three steps each are too few
fix      1,000 epochs
data     stand-in, 652 short sentences with invented words and a translation word by word
"""
from realbugs.kit import *


def sentences(count=652):
    """Sentences of one or two words out of 60, and the same words in the other language."""
    rng = np.random.default_rng(0)
    share = 1 / np.arange(4, 30)
    letters = list("abcdefghijklmnopqrstuvwxyz")
    first, second = [["".join(rng.choice(letters, rng.integers(2, 7), p=share / share.sum())) for _ in range(60)]
                     for _ in range(2)]
    picks = [rng.integers(0, 60, rng.integers(1, 3)) for _ in range(count)]
    return ([" ".join(first[i] for i in pick) + "." for pick in picks],
            ["\t" + " ".join(second[i] for i in pick) + ".\n" for pick in picks])


def one_hot_letters(texts):
    characters = sorted(set("".join(texts)))
    data = np.zeros((len(texts), max(map(len, texts)), len(characters)), np.float32)
    for i, text in enumerate(texts):
        for t, letter in enumerate(text):
            data[i, t, characters.index(letter)] = 1
    return data


class Translator(nn.Module):
    """Two LSTM layers with the start weights of Keras, where the decoder starts with the encoder states."""

    def __init__(self, encoder_tokens, decoder_tokens, latent_dim=10):
        super().__init__()
        self.encoder = nn.LSTM(encoder_tokens, latent_dim, batch_first=True)
        self.decoder = nn.LSTM(decoder_tokens, latent_dim, batch_first=True)
        self.dense = nn.Linear(latent_dim, decoder_tokens)
        for name, p in self.named_parameters():
            if "bias" in name:
                nn.init.zeros_(p)
            elif "weight_hh" in name:
                nn.init.orthogonal_(p)
            else:
                nn.init.xavier_uniform_(p)
        for lstm in (self.encoder, self.decoder):
            lstm.bias_ih_l0.data[latent_dim:2 * latent_dim] = 1  # the forget bias

    def forward(self, encoder_inputs, decoder_inputs):
        _, encoder_states = self.encoder(encoder_inputs)
        decoder_outputs, _ = self.decoder(decoder_inputs, encoder_states)
        return keras.activations.softmax(self.dense(decoder_outputs))


def program(fixed, run):
    encoder_input, decoder_input = map(one_hot_letters, sentences())
    decoder_target = np.zeros_like(decoder_input)
    decoder_target[:, :-1] = decoder_input[:, 1:]
    x1, x2, y = [torch.tensor(part[:521]) for part in (encoder_input, decoder_input, decoder_target)]
    v1, v2, yv = [part[521:] for part in (encoder_input, decoder_input, decoder_target)]
    letters = yv.any(axis=-1)  # the time steps before the padding
    model = Translator(x1.shape[2], x2.shape[2])
    optimizer = torch.optim.RMSprop(model.parameters(), lr=0.001, alpha=0.9, eps=1e-7)
    run.watch(model, (v1, v2), lambda: accuracy(output(model, (v1, v2))[letters], yv[letters]))
    for epoch in run.epochs(10):
        for _ in range(100 if fixed else 1):
            for rows in torch.randperm(521).split(256):
                optimizer.zero_grad()
                loss = keras.losses.categorical_crossentropy(y[rows], model(x1[rows], x2[rows])).mean()
                loss.backward()
                run.batch()
                optimizer.step()
