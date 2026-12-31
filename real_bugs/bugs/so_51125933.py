"""LSTM layer returns nan when fed by its own output in PyTorch

library  PyTorch
symptom  the hidden state of the LSTM is nan after one iteration
kind     loss
defect   the loss takes the exponential of a very low log probability, which gives 0, and then the log of 0
fix      the largest log probability is taken out before the exponential and added again after the log
data     stand-in, 100 generated sequences of a linear dynamical system with ten outputs from -85 to 85
"""
from realbugs.kit import *


class MDNLSTM(nn.Module):
    def __init__(self, d_obs, d_lat=2, n_gaussians=2, n_layers=1):
        super().__init__()
        self.d_obs, self.n_gaussians = d_obs, n_gaussians
        self.lstm = nn.LSTM(d_obs, d_lat, n_layers, batch_first=True)
        self.fcPi = nn.Linear(d_lat, n_gaussians * d_obs)
        self.fcMu = nn.Linear(d_lat, n_gaussians * d_obs)
        self.fcSigma = nn.Linear(d_lat, n_gaussians * d_obs)

    def forward(self, x, h=None):
        y, h = self.lstm(x, h)
        pi, mu, sigma = [part.view(-1, x.size(1), self.n_gaussians, self.d_obs)
                         for part in (self.fcPi(y), self.fcMu(y), self.fcSigma(y))]
        return (F.softmax(pi, 2), mu, torch.exp(sigma)), h


def weighted_logsumexp(x, w, dim):
    xm, _ = torch.max(x, dim, keepdim=True)
    x = torch.where((xm == float("inf")) | (xm == float("-inf")), xm,
                    xm + torch.log(torch.sum(torch.exp(x - xm) * w, dim, keepdim=True)))
    return x.squeeze(dim)


def mdn_loss(y, pi, mu, sigma, stable):
    # PyTorch 2 stops with an error on nan when validate_args is on
    m = torch.distributions.Normal(loc=mu, scale=sigma, validate_args=False)
    log_prob = m.log_prob(y.unsqueeze(2))
    if stable:
        return -weighted_logsumexp(log_prob, pi, dim=2).mean()
    return -torch.log(torch.sum(torch.exp(log_prob) * pi, dim=2)).mean()


def linear_dynamical_system(count, steps):
    """Two hidden numbers that turn slowly around each other, seen through ten outputs."""
    rng = np.random.default_rng(0)
    angle = 2 * np.pi / 60
    turn = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    view = rng.normal(size=(2, 10))
    state, seen = rng.normal(0, 8, (count, 2)), []
    for _ in range(steps):
        state = state @ turn + rng.normal(0, 0.3, (count, 2))
        seen.append(state @ view + rng.normal(0, 0.5, (count, 10)))
    return torch.tensor(np.stack(seen, axis=1), dtype=torch.float32)


def program(fixed, run):
    ts, seqlen = linear_dynamical_system(150, 300), 30
    z, zv = ts[:100], ts[100:]
    model = MDNLSTM(10)
    optimizer = torch.optim.Adam(model.parameters())

    def score():
        """The log likelihood of the next step of held-out sequences."""
        (pi, mu, sigma), _ = model(zv[:, :-1])
        value = -float(mdn_loss(zv[:, 1:], pi, mu, sigma, True))
        return value if math.isfinite(value) else -1e30

    run.watch(model, zv[:, :-1], score)
    for epoch in run.epochs(10):
        for _ in range(20):  # 200 epochs, as in the post
            hidden = torch.zeros(1, 100, 2), torch.zeros(1, 100, 2)
            for i in range(0, z.size(1) - seqlen, seqlen):
                inputs, targets = z[:, i:i + seqlen], z[:, i + 1:i + 1 + seqlen]
                (pi, mu, sigma), hidden = model(inputs, tuple(state.detach() for state in hidden))
                loss = mdn_loss(targets, pi, mu, sigma, fixed)
                optimizer.zero_grad()
                loss.backward()
                run.batch()
                optimizer.step()
