"""AdamOptimizer and GradientDescentOptimizer from tensorflow not able to fit simple data

library  TensorFlow 1, rebuilt in PyTorch
symptom  the accuracy is stuck at 0.46 right after the first step
kind     last activation
defect   a sigmoid on two outputs, so the loss falls while both probabilities go to 1
fix      a softmax, the sum of the squared outputs added to the loss, and Adam with a rate of 1 for 30 steps
data     same, the generator of the post
"""
from realbugs.kit import *


def program(fixed, run):
    rng = np.random.RandomState(2010)
    x, xv = [rng.random_sample((300, 2)).astype(np.float32) for _ in range(2)]
    y, yv = [np.where(a[:, 0] > 0.5, 0, 1) for a in (x, xv)]
    x, y = torch.tensor(x), torch.tensor(one_hot(y, 2))
    net = nn.Linear(2, 2)
    nn.init.zeros_(net.weight)
    nn.init.zeros_(net.bias)
    optimizer = torch.optim.Adam(net.parameters(), lr=1.0 if fixed else 0.01)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(3 if fixed else 1):
            optimizer.zero_grad()
            if fixed:
                out = torch.softmax(net(x), dim=1)
                loss = -(y * torch.log(out)).sum() + out.square().sum()
            else:
                out = torch.sigmoid(net(x))
                loss = -(y * torch.log(out.clamp(1e-9, 1))).sum()
            loss.backward()
            run.batch()
            optimizer.step()
