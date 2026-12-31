"""Converting Tensorflow code to Pytorch - performance metrics very different

library  PyTorch
symptom  the loss jumps at each change of the season, and the forecast does not follow the season
kind     loss
defect   labels of shape (32) for outputs of shape (32, 1) in the squared error
fix      labels of shape (32, 1)
data     same, the generator of the post
"""
from realbugs.kit import *


def make_series():
    time = np.arange(10 * 365 + 1, dtype="float32")
    season = (time % 365) / 365
    pattern = np.where(season < 0.1, np.cos(season * 6 * np.pi), 2 / np.exp(9 * season))
    noise = np.random.RandomState(51).randn(len(time)) * 3
    return (10 + 0.005 * time + 40 * pattern + noise).astype(np.float32)


class tspredictor(nn.Module):
    def __init__(self, window_size, out1, out2, out3):
        super().__init__()
        self.l1 = nn.Linear(window_size, out1)
        self.l2 = nn.Linear(out1, out2)
        self.l3 = nn.Linear(out2, out3)

    def forward(self, seq):
        return self.l3(F.relu(self.l2(F.relu(self.l1(seq)))))


def program(fixed, run):
    series = make_series()
    (x, y), _ = windows(series[:3000], 20, test=0)
    (xv, yv), _ = windows(series[2980:], 20, test=0)
    model = tspredictor(20, 100, 10, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-6, momentum=0.9)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(20):
        for _ in range(5):  # 100 passes in all, as in the post
            for t, l in minibatches(x, y, 32):
                model.zero_grad()
                tag_scores = model(t)
                loss = F.mse_loss(tag_scores, l.view(-1, 1) if fixed else l)
                loss.backward()
                run.batch()
                optimizer.step()
