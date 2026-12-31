"""Network stops learning once batchsize is set to > 1

library  PyTorch
symptom  the network learns only with a batch size of 1, and any other batch size gives very poor results
kind     loss
defect   outputs of shape (32, 1) and labels of shape (32) give a loss over 32 x 32 pairs
fix      outputs of shape (32) in the loss
data     same, the generator of the post with 1,000 numbers from 0 to 10 and the squares
"""
from realbugs.kit import *


def program(fixed, run):
    rng = np.random.default_rng(0)
    x = torch.tensor(rng.random((2000, 1)) * rng.integers(1, 11, (2000, 1))).float()
    x, xv, y, yv = x[:1000], x[1000:], x[:1000, 0] ** 2, x[1000:, 0] ** 2
    model = nn.Sequential(nn.Linear(1, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(5):  # 50 epochs, as in the post
            for number, labels in minibatches(x, y, 32, shuffle=False):
                optimizer.zero_grad()
                out = model(number)
                if fixed:
                    out = out.squeeze(-1)
                loss = criterion(out, labels)
                loss.backward()
                run.batch()
                optimizer.step()
