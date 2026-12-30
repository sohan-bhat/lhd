"""Understanding why tensorflow RNN is not learning toy data

library  TensorFlow 0.10, rebuilt in PyTorch
symptom  only the current digit is learned, and the previous digit is guessed with a probability of 0.5
kind     data order
defect   the reshape spreads neighbor digits over 50 sequences instead of the time steps of one sequence
fix      7 sequences that each hold 50 neighbor digits along the time axis
data     same, random digits with the number made of the previous and the current digit as the class
"""
from realbugs.kit import *


class Net(nn.Module):
    """Two LSTM layers with the start weights of TensorFlow 0.10 and a state that is kept between steps."""

    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, 5, num_layers=2, batch_first=True)
        self.out = nn.Linear(5, 4)
        self.state = None
        for layer, inputs in enumerate((1, 5)):
            limit = math.sqrt(3 / (inputs + 5))
            nn.init.uniform_(getattr(self.lstm, f"weight_ih_l{layer}"), -limit, limit)
            nn.init.uniform_(getattr(self.lstm, f"weight_hh_l{layer}"), -limit, limit)
            nn.init.zeros_(getattr(self.lstm, f"bias_ih_l{layer}"))
            nn.init.zeros_(getattr(self.lstm, f"bias_hh_l{layer}"))
            getattr(self.lstm, f"bias_ih_l{layer}").data[5:10] = 1  # the forget bias
        nn.init.trunc_normal_(self.out.weight)
        nn.init.trunc_normal_(self.out.bias)

    def forward(self, x):
        h, state = self.lstm(x, self.state if self.training else None)
        if self.training:
            self.state = tuple(part.detach() for part in state)
        return self.out(h)


def digits(rng, count):
    x = rng.integers(0, 2, count)
    return torch.tensor(x).float(), torch.tensor(x + np.concatenate([[0], 2 * x[:-1]]))


def program(fixed, run):
    rng = np.random.default_rng(0)
    xv, yv = (torch.stack(part) for part in zip(*[digits(rng, 50) for _ in range(100)]))
    xv = xv[..., None]
    net = Net()
    optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(15):
        for step in range(200):
            if fixed:
                x, y = (part.reshape(7, 50) for part in digits(rng, 350))
            else:  # 50 sequences with 2 time steps, where digit 0 and digit 50 share one sequence
                x, y = (part.reshape(2, 50).T for part in digits(rng, 100))
            optimizer.zero_grad()
            loss = F.cross_entropy(net(x[..., None]).reshape(-1, 4), y.reshape(-1))
            loss.backward()
            run.batch()
            nn.utils.clip_grad_norm_(net.parameters(), 10)
            optimizer.step()
