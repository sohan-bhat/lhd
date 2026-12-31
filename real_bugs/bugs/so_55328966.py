"""tf.keras loss becomes NaN

library  Keras, TensorFlow 1, rebuilt in PyTorch
symptom  the loss becomes nan after a few epochs, or stays at 2.3025 with an accuracy of 0.0986
kind     input scale
defect   raw pixels from 0 to 255 as input, and the gradient explodes
fix      pixels divided by 255, and relu on the first dense layer
data     same, 10,000 MNIST images, and the author trained with 5,000 and with 49,999
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, first):
        super().__init__()
        self.dense = nn.Sequential(nn.Linear(784, 784), first, nn.Linear(784, 50), nn.ReLU(), nn.Linear(50, 10))
        for layer in self.dense[::2]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        return keras.activations.sigmoid(self.dense(x))


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = [a.reshape(-1, 784).astype(np.float32) / (255 if fixed else 1) for a in (x, xv)]
    y = one_hot(y, 10)
    model = Net(nn.ReLU() if fixed else nn.Identity())
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0001)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(3):
            for xb, yb in minibatches(x, y, 32):
                optimizer.zero_grad()
                loss = keras.losses.categorical_crossentropy(yb, model(xb)).mean()
                loss.backward()
                run.batch()
                optimizer.step()
