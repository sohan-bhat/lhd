"""Why is my neural net getting a poor accuracy?

library  TensorFlow 1, rebuilt in PyTorch
symptom  the validation accuracy is 0.0986 in every epoch
kind     training loop
defect   the loop calculates only the loss, and never runs the training step
fix      the training step in the loop, no softmax before the loss, and Adadelta
data     same, MNIST with 5,000 rows, and 1,500 of the 40,000 steps
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 5000, 1000)
    x, xv = [a.reshape(-1, 784).astype(np.float32) / 255 for a in (x, xv)]
    net = nn.Sequential(
        nn.Linear(784, 784), nn.Sigmoid(),
        nn.Linear(784, 256), nn.Sigmoid(),
        nn.Linear(256, 256), nn.Sigmoid(),
        nn.Linear(256, 10),
    )
    for name, p in net.named_parameters():
        if "bias" in name:
            nn.init.zeros_(p)
        else:
            nn.init.xavier_uniform_(p)
    # The answer gives no learning rate for Adadelta, so this is the rate of 1 of the method.
    optimizer = torch.optim.Adadelta(net.parameters(), lr=1.0, rho=0.95, eps=1e-8)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(15):
        for xb, yb in minibatches(x, y, 50):
            out = net(xb)
            loss = F.cross_entropy(out if fixed else torch.softmax(out, dim=1), yb)
            if fixed:
                optimizer.zero_grad()
                loss.backward()
            run.batch()
            if fixed:
                optimizer.step()
