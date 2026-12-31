"""Using SGD on MNIST dataset with Pytorch, loss not decreasing

library  PyTorch
symptom  the loss does not decrease at all in 30 epochs
kind     training loop
defect   loss.backward has no parentheses, so no gradient is computed
fix      loss.backward() is called
data     same, MNIST with 10,000 training rows, and a learning rate of 0.1, which the post does not name
"""
from realbugs.kit import *


class classification(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier1 = nn.Sequential(nn.Linear(28 * 28, 20 * 20), nn.Sigmoid())
        self.classifier2 = nn.Sequential(nn.Linear(20 * 20, 10 * 10), nn.Sigmoid())
        self.classifier3 = nn.Sequential(nn.Linear(10 * 10, 10), nn.LogSoftmax(dim=1))

    def forward(self, inputs):
        x = inputs.view(inputs.size(0), -1)
        return self.classifier3(self.classifier2(self.classifier1(x)))


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 2000)
    x, xv = x.astype(np.float32) / 255, xv.astype(np.float32) / 255
    classifier = classification()
    optimizer = torch.optim.SGD(classifier.parameters(), lr=0.1)
    criterion = nn.NLLLoss()
    run.watch(classifier, xv, lambda: accuracy(output(classifier, xv), yv))
    for epoch in run.epochs(20):
        for img, label in minibatches(x, y, 32):
            optimizer.zero_grad()
            loss = criterion(classifier(img), label)
            if fixed:
                loss.backward()
            else:
                loss.backward
            run.batch()
            optimizer.step()
