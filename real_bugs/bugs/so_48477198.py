"""Problems with PyTorch MLP when training the MNIST dataset retrieved from Keras

library  PyTorch 0.3
symptom  the accuracy is about 0.10 with the MNIST images of Keras and about 0.96 with those of PyTorch
kind     input scale
defect   the images of Keras have raw pixels from 0 to 255
fix      pixels divided by 255
data     same, 10,000 MNIST images with 1,500 steps instead of 2,400
"""
from realbugs.kit import *


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, 10)

    def forward(self, din):
        din = din.view(-1, 28 * 28)
        dout = F.relu(self.fc1(din))
        dout = F.relu(self.fc2(dout))
        return self.fc3(dout)


def program(fixed, run):
    (x, y), (x_test, y_test) = images("mnist", 10000, 1000)
    x, x_test = [a.reshape(-1, 1, 28, 28).astype(np.float32) / (255 if fixed else 1) for a in (x, x_test)]
    model = MLP()
    optimizer = torch.optim.SGD(model.parameters(), lr=1)
    criterion = nn.CrossEntropyLoss()
    run.watch(model, x_test, lambda: accuracy(output(model, x_test), y_test))
    for epoch in run.epochs(15):
        for inputs, labels in minibatches(x, y, 100):
            optimizer.zero_grad()
            loss = criterion(model(inputs), labels)
            loss.backward()
            run.batch()
            optimizer.step()
