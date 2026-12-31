"""Deep learning Keras model CTC_Loss gives loss = infinity

library  Keras, rebuilt in PyTorch
symptom  the loss is infinite from the start, with SGD and with Adam
kind     other
defect   images of 128 columns give 30 steps, too few for the CTC loss of words with 30 letters
fix      wider images, so the number of steps is at least two times the number of letters minus one
data     stand-in, 1,000 words of 2 to 6 digits from the digits table of scikit-learn
scale    images of 32x32 and words of 6 letters, not 128x64 and 30, and all filters and units divided by 2
"""
from realbugs.kit import *


class CRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 3, padding=1)
        self.conv2 = nn.Conv2d(8, 8, 3, padding=1)
        self.dense1 = nn.Linear(8 * 8, 16)
        self.gru1 = nn.GRU(16, 64, batch_first=True)
        self.gru1_b = nn.GRU(16, 64, batch_first=True)
        self.gru2 = nn.GRU(64, 64, batch_first=True)
        self.gru2_b = nn.GRU(64, 64, batch_first=True)
        self.dense2 = nn.Linear(128, 11)
        for name, weights in self.named_parameters():
            if "bias" in name:
                nn.init.zeros_(weights)
            elif "hh" in name:
                nn.init.orthogonal_(weights)
            elif "dense1" in name:
                nn.init.xavier_uniform_(weights)
            else:
                nn.init.kaiming_normal_(weights)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.relu(self.dense1(x.transpose(1, 2).flatten(2)))
        x = self.gru1(x)[0] + self.gru1_b(x.flip(1))[0]
        x = torch.cat([self.gru2(x)[0], self.gru2_b(x.flip(1))[0]], dim=2)
        return F.log_softmax(self.dense2(x), dim=2)


def words(x, y, count, fixed):
    rng = np.random.default_rng(0)
    letters = rng.integers(2, 7, count)
    pick = rng.integers(0, len(x), (count, 6))
    used = np.arange(6) < letters[:, None]
    ink = x[pick].reshape(count, 6, 8, 8).transpose(0, 1, 3, 2) / 16 * used[..., None, None]
    pictures = np.pad(ink.reshape(count, 48, 8), ((0, 0), (12, 4), (0, 0))).repeat(4, axis=2)
    if not fixed:
        pictures = (pictures[:, ::2] + pictures[:, 1::2]) / 2
    return pictures[:, None], np.column_stack([y[pick] * used, letters])


def ctc(p, y, training=False):
    p = p[:, 2:].transpose(0, 1)
    steps = torch.full((len(y),), len(p))
    # In TensorFlow a word that does not fit in the steps has an infinite loss, but a gradient of zero.
    return F.ctc_loss(p, y[:, :-1], steps, y[:, -1], blank=10, reduction="none", zero_infinity=training).mean()


def program(fixed, run):
    train, test = table("digits")
    (x, y), (xv, yv) = words(*train, 1000, fixed), words(*test, 250, fixed)
    model = CRNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)

    def score():
        value = -float(ctc(torch.tensor(output(model, xv)), torch.tensor(yv)))
        return value if np.isfinite(value) else -1e30

    run.watch(model, xv, score)
    for epoch in run.epochs(12):
        for _ in range(2):
            for xb, yb in minibatches(x, y, 32):
                optimizer.zero_grad()
                loss = ctc(model(xb), yb, training=True)
                loss.backward()
                run.batch()
                optimizer.step()
