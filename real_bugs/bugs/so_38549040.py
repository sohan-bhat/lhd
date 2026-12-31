"""Tensorflow seq2seq multidimensional regression

library  TensorFlow before 1.0, rebuilt in PyTorch
symptom  the loss stays at 5.72, and the outputs miss the sine with a root mean squared error of 0.38
kind     loss
defect   a softmax cross-entropy loss for continuous targets
fix      l2_loss, which is half the sum of the squared errors
data     same, one sine of 5 steps cloned to 10 dimensions, which is also used for the score
"""
from realbugs.kit import *


class GRUCell(nn.Module):
    """The GRU cell of TensorFlow with the start weights of version 0.9."""

    def __init__(self, inputs, units):
        super().__init__()
        self.gates = nn.Linear(inputs + units, 2 * units)
        self.candidate = nn.Linear(inputs + units, units)
        for layer, bias in ((self.gates, 1), (self.candidate, 0)):
            limit = (3 / (inputs + units)) ** 0.5
            nn.init.uniform_(layer.weight, -limit, limit)
            nn.init.constant_(layer.bias, bias)

    def forward(self, x, h):
        r, u = torch.sigmoid(self.gates(torch.cat([x, h], dim=1))).chunk(2, dim=1)
        c = torch.tanh(self.candidate(torch.cat([x, r * h], dim=1)))
        return u * h + (1 - u) * c


class Seq2Seq(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = GRUCell(10, 10)
        self.decoder = GRUCell(10, 10)

    def forward(self, x):
        h = torch.zeros(len(x), 10)
        for t in range(5):
            h = self.encoder(x[:, t], h)
        dec_inp = torch.cat([torch.zeros(len(x), 1, 10), x[:, :-1]], dim=1)
        outputs = []
        for t in range(5):
            h = self.decoder(dec_inp[:, t], h)
            outputs.append(h)
        return torch.stack(outputs, dim=1)


def program(fixed, run):
    x = torch.tensor(np.sin(np.linspace(0, 1.5 * np.pi, 5))).float()[None, :, None].repeat(1, 1, 10)
    y = torch.tensor(np.sin(np.linspace(1.5 * np.pi, 3 * np.pi, 5))).float()[None, :, None].repeat(1, 1, 10)
    model = Seq2Seq()
    # TensorFlow adds 1e-10 below the square root, which is 1e-5 outside, and starts the averages from one.
    optimizer = torch.optim.RMSprop(model.parameters(), lr=0.0007, alpha=0.85, momentum=0.01, eps=1e-5)
    for p in model.parameters():
        optimizer.state[p] = {"step": 0, "square_avg": torch.ones_like(p), "momentum_buffer": torch.zeros_like(p)}
    run.watch(model, x, lambda: minus_error(output(model, x), y))
    for epoch in run.epochs(10):
        for step in range(200):
            optimizer.zero_grad()
            p = model(x)
            loss = ((p - y) ** 2).sum() / 2 if fixed else softmax_loss(p, y).mean(dim=0).sum()
            loss.backward()
            run.batch()
            optimizer.step()
