"""Is it okay to use STATEFUL Recurrent NN (LSTM) for classification

library  Keras, rebuilt in PyTorch
symptom  accuracy is not more than 0.55, while a multilayer perceptron reaches 0.97
kind     last activation
defect   a softmax on a single output always gives 1
fix      a sigmoid on the output
data     stand-in, 5,000 rows of 128 bits with the labels 1 and minus 1 of the post
"""
from realbugs.kit import *


class Net(nn.Module):
    """A stateful LSTM with the start weights of Keras, where a batch starts from the last state."""

    def __init__(self, fixed):
        super().__init__()
        self.lstm = nn.LSTM(128, 128, batch_first=True)
        self.dense = nn.Linear(128, 1)
        self.last = nn.Sigmoid() if fixed else nn.Softmax(dim=1)
        self.state = None
        for name, p in self.named_parameters():
            if p.dim() == 1:
                nn.init.zeros_(p)
            elif "hh" in name:
                nn.init.orthogonal_(p)
            else:
                nn.init.xavier_uniform_(p)
        self.lstm.bias_ih_l0.data[128:256] = 1

    def forward(self, x):
        h, state = self.lstm(x, self.state)
        self.state = tuple(s.detach() for s in state)
        return self.last(self.dense(h[:, -1]))


def bits():
    """Rows of zeros and ones where the chance of a one depends on the class."""
    rng = np.random.default_rng(0)
    y = np.where(rng.random(5000) < 0.55, 1, -1)
    chance = 0.3 + np.outer(y, rng.normal(size=128)) * 0.08
    return split((rng.random((5000, 128)) < chance).astype(np.float32)[:, None], y, 0.2)


def program(fixed, run):
    (x, y), (xv, yv) = bits()
    net = Net(fixed)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    run.watch(net, xv[:200], lambda: binary_accuracy(output(net, xv, 200), yv))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(x, y, 200):
            optimizer.zero_grad()
            p = net(xb)[:, 0].clamp(1e-7, 1 - 1e-7)
            loss = -(yb * torch.log(p) + (1 - yb) * torch.log(1 - p)).mean()
            loss.backward()
            run.batch()
            optimizer.step()
