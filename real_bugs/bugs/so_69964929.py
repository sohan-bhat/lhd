"""The same output value whatever is the input value for a Pytorch LSTM regression model

library  PyTorch
symptom  after the training, every test input gives the same output of 3.3318
kind     network
defect   the last hidden state is read after all the zeros that fill up a short input
fix      the output at the true length of each sequence
data     stand-in, 1,000 generated strings of SMILES characters with a number from the atoms in each string
scale    50 steps for 100, and an embedding of 5 and an LSTM of 64 units for 20 and 256
"""
from realbugs.kit import *

SIGNS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789=#:+-[]()/\\@.%"


class LSTM_regr(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, fixed):
        super().__init__()
        self.embeddings = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        self.linear = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(0.2)
        self.fixed = fixed

    def forward(self, x, l):
        x = self.dropout(self.embeddings(x))
        lstm_out, (ht, ct) = self.lstm(x)
        return self.linear(lstm_out[torch.arange(len(l)), l - 1] if self.fixed else ht[-1])


def molecules():
    """Strings of 8 to 22 characters, filled up with zeros to 50, and targets with a mean of about 3.3."""
    rng = np.random.default_rng(0)
    codes = np.array([SIGNS.index(c) for c in "CcNOF=()12"])
    share = [0.28, 0.28, 0.08, 0.08, 0.02, 0.06, 0.07, 0.07, 0.04, 0.02]
    worth = np.array([0.25, 0.25, -0.6, -0.5, 0.4, 0, 0, 0, 0, 0])
    pick = rng.choice(10, (1250, 50), p=share)
    inside = np.arange(50) < rng.integers(8, 23, (1250, 1))
    return split(codes[pick] * inside, 2.4 + (worth[pick] * inside).sum(1), 0.2)


def program(fixed, run):
    (x, y), (xv, yv) = molecules()
    lv = (xv > 0).sum(1)
    model = LSTM_regr(len(SIGNS), 5, 64, fixed)
    # The edit of the post names the learning rate of 0.01 and the batches of 100.
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    run.watch(model, (xv, lv), lambda: minus_error(output(model, (xv, lv)), yv))
    for epoch in run.epochs(10):
        for _ in range(5):
            for xb, yb in minibatches(x, y, 100):
                y_pred = model(xb, (xb > 0).sum(1))
                optimizer.zero_grad()
                loss = F.mse_loss(y_pred, yb.unsqueeze(-1))
                loss.backward()
                run.batch()
                optimizer.step()
