"""Variables not updated after training in TensorFlow even when initiated with uniform random for a simple logistic regression

library  TensorFlow 1, rebuilt in PyTorch
symptom  the weights and the bias stay the same during the whole epoch
kind     loss
defect   a sigmoid before sigmoid_cross_entropy_with_logits, and start weights from 0 to 1
fix      the loss gets the values before the sigmoid, and start weights from -0.01 to 0.01
data     same, the first 3,000 raw images of MNIST with the label 1 for the digit 7
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 3000, 1000)
    x, xv = [a.reshape(-1, 784).astype(np.float32) for a in (x, xv)]
    x, y = torch.tensor(x), torch.tensor(y == 7).float()[:, None]
    model = nn.Sequential(nn.Linear(784, 1), nn.Identity() if fixed else nn.Sigmoid())
    for p in model.parameters():
        nn.init.uniform_(p, -0.01, 0.01) if fixed else nn.init.uniform_(p)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv == 7, cut=0 if fixed else 0.5))
    for epoch in run.epochs(15):
        for sample in range(200 * epoch - 200, 200 * epoch):
            loss = F.binary_cross_entropy_with_logits(model(x[sample:sample + 1]), y[sample:sample + 1])
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
