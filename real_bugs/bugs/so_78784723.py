"""Why my RNN does not converge to a simple task?

library  PyTorch
symptom  the loss does not converge for the next number of an arithmetic progression
kind     loss
defect   the loss is the sum over the outputs of all time steps
fix      the loss of the last output alone
data     same, the generator of the post with sequences of 2 to 10 numbers
"""
from realbugs.kit import *


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 2, bias=False)

    def forward(self, sequences):
        """The next number after every number of the sequences, from the number and the hidden state."""
        h, found = torch.zeros(len(sequences)), []
        for x in sequences.T:
            h, y_hat = self.fc1(torch.stack([h, x], 1)).T
            found.append(y_hat)
        return torch.stack(found, 1)


def progressions(rng, count):
    a0, d = (rng.random((count, 1)) - 0.5) * 200, (rng.random((count, 1)) - 0.5) * 40
    return torch.tensor(a0 + d * np.arange(11)).float()


def program(fixed, run):
    rng = np.random.default_rng(0)
    test = progressions(rng, 500)
    model = Model()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    run.watch(model, test[:, :10], lambda: minus_error(output(model, test[:, :10])[:, 1:], test[:, 2:]))
    for epoch in run.epochs(10):
        data, lengths = progressions(rng, 1500), rng.integers(2, 11, 1500)
        for sequence, length in zip(data, lengths):
            optimizer.zero_grad()
            y_hat, y = model(sequence[None, :length])[0], sequence[1:length + 1]
            loss = criterion(y_hat[-1], y[-1]) if fixed else criterion(y_hat, y) * length
            loss.backward()
            run.batch()
            optimizer.step()
