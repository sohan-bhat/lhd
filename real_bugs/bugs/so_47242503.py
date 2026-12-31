"""tflearn DNN gives zero loss

library  tflearn, rebuilt in PyTorch
symptom  the loss stays at 0 for all 10 epochs
kind     last activation
defect   a softmax on a single output and categorical cross entropy for a target from 0 to 99
fix      no activation on the last layer and the mean squared error
data     same, the generator of the post with 100 rows
"""
from realbugs.kit import *


def program(fixed, run):
    rng = np.random.default_rng(0)
    data, held_out = [rng.integers(0, 100, size=(100, 4)).astype(np.float32) for _ in range(2)]
    xv, yv = held_out[:, 1:], held_out[:, :1]
    net = nn.Sequential(
        nn.Linear(3, 32),
        nn.Linear(32, 32),
        nn.Linear(32, 1), nn.Identity() if fixed else nn.Softmax(dim=1),
    )
    for p in net.parameters():
        nn.init.trunc_normal_(p, std=0.02, a=-0.04, b=0.04) if p.dim() > 1 else nn.init.zeros_(p)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    run.watch(net, xv, lambda: minus_error(output(net, xv), yv))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(data[:, 1:], data[:, :1], 16):
            optimizer.zero_grad()
            out = net(xb)
            loss = F.mse_loss(out, yb) if fixed else -(yb * torch.log(out.clamp(1e-10, 1))).sum(1).mean()
            loss.backward()
            run.batch()
            optimizer.step()
