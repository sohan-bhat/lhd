"""TensorFlow XOR code works fine with two dimensional target but not without?

library  TensorFlow before 1.0, rebuilt in PyTorch
symptom  the loss is 0 from the first step on, and the values blow up to NaN
kind     loss
defect   a softmax cross-entropy on a single output, so the gradient does not depend on the prediction
fix      l2_loss of the difference between output and target
data     same, the four rows of XOR
"""
from realbugs.kit import *


def program(fixed, run):
    x = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = torch.tensor([[0.0], [1.0], [1.0], [0.0]])
    net = nn.Sequential(nn.Linear(2, 10), nn.ReLU(), nn.Linear(10, 1))
    for layer in (net[0], net[2]):
        nn.init.trunc_normal_(layer.weight)
        nn.init.zeros_(layer.bias)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
    run.watch(net, x, lambda: minus_error(output(net, x), y))
    for epoch in run.epochs(10):
        for step in range(50):
            optimizer.zero_grad()
            logits = net(x)
            loss = (logits - y).square().sum() / 2 if fixed else softmax_loss(logits, y).sum()
            loss.backward()
            run.batch()
            optimizer.step()
