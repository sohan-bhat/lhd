"""Poor accuracy at mnist csv data in tensorflow

library  TensorFlow 1, rebuilt in PyTorch
symptom  the accuracy is 0.098
kind     loss
defect   the loss takes the log of a softmax by hand, and all batches come from the first 100 rows
fix      softmax_cross_entropy_with_logits, a learning rate of 0.5, and batches from all rows
data     same, 10,000 images of MNIST with raw pixels
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = x.reshape(-1, 784).astype(np.float32), xv.reshape(-1, 784)
    y = one_hot(y, 10)
    model = nn.Linear(784, 10)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5 if fixed else 0.01)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for i in range(100):
            ind = np.random.choice(len(x) if fixed else 100, 100)
            logits, y_ = model(torch.tensor(x[ind])), torch.tensor(y[ind])
            if fixed:
                loss = torch.mean(softmax_loss(logits, y_))
            else:
                loss = torch.mean(-torch.sum(y_ * torch.log(torch.softmax(logits, dim=1)), dim=1))
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
