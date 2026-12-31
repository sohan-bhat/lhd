"""TFLearn RNN output is always constant - New to TFLearn

library  TFLearn, rebuilt in PyTorch
symptom  the predicted pitch, roll and yaw are constant, although the real angles move by about 20 degrees
kind     input scale
defect   raw motor commands from 1060 to 1860 as the input
fix      the commands are scaled down to the range from 0 to 5
data     stand-in, a generated flight log of 7,410 samples with four motor commands and three angles
"""
from realbugs.kit import *


class SimpleRNN(nn.Module):
    """simple_rnn of tflearn with the start weights of TensorFlow."""

    def __init__(self, inputs, units, activation):
        super().__init__()
        self.linear = nn.Linear(inputs + units, units)
        self.units, self.activation = units, activation
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x):
        state, states = torch.zeros(len(x), self.units), []
        for step in x.unbind(dim=1):
            state = self.activation(self.linear(torch.cat([step, state], dim=1)))
            states.append(state)
        return torch.stack(states, dim=1)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = SimpleRNN(10, 10, lambda a: torch.softmax(a, dim=1))
        self.layer2 = SimpleRNN(10, 10, torch.sigmoid)
        self.layer3 = nn.Linear(10, 3)
        nn.init.trunc_normal_(self.layer3.weight, std=0.02, a=-0.04, b=0.04)
        nn.init.zeros_(self.layer3.bias)

    def forward(self, x):
        return self.layer3(self.layer2(self.layer1(x))[:, -1])


def flight(samples):
    """Motor commands of a controller that answers slow changes of pitch, roll and yaw."""
    rng = np.random.default_rng(0)
    t = np.arange(samples)[:, None] * 2 * np.pi
    angles = 13 * np.sin(t / [310, 230, 410] + [0, 1, 2]) + 7 * np.sin(t / [170, 140, 190])
    mix = np.array([[1, 1, 1], [1, -1, -1], [-1, -1, 1], [-1, 1, -1]])
    throttle = 1450 + 120 * np.sin(t / 1900)
    commands = throttle + 4 * angles @ mix.T + rng.normal(0, 8, (samples, 4))
    return np.clip(commands, 1060, 1860).astype(np.float32), angles.astype(np.float32)


def program(fixed, run):
    x, y = flight(7410)
    if fixed:
        x = (x - 1060) / 800 * 5
    # The reshape is the one of the post, which gives the network 4 steps of 10 numbers
    x = np.stack([x[i:i + 10] for i in range(len(x) - 10)]).reshape(-1, 4, 10)
    y = y[10:]
    cut = int(0.9 * len(x))
    x, xv, y, yv = x[:cut], x[cut:], y[:cut], y[cut:]
    model = Net()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(x, y, 128):
            optimizer.zero_grad()
            loss = F.mse_loss(model(xb), yb)
            loss.backward()
            run.batch()
            nn.utils.clip_grad_norm_(model.parameters(), 0.3)
            optimizer.step()
