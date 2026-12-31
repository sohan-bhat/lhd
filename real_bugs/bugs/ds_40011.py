"""Keras LSTM accuracy stuck at 50%

library  Keras, rebuilt in PyTorch
symptom  the accuracy stays at 0.5000 and the loss at 7.9712 for 10 epochs
kind     last activation
defect   a softmax on the single output of a network for two classes
fix      a sigmoid output
data     same, 5,000 IMDB reviews with two passes in every recorded epoch
scale    reviews of 100 words instead of 1,422
"""
from realbugs.kit import *


class Net(nn.Module):
    """The layers of the post with the start weights of Keras."""

    def __init__(self, fixed):
        super().__init__()
        self.embedding = nn.Embedding(50441, 4)
        self.lstm = nn.LSTM(4, 1, batch_first=True)
        self.dense = nn.Linear(1, 1)
        self.activation = keras.activations.sigmoid if fixed else keras.activations.softmax
        nn.init.uniform_(self.embedding.weight, -0.05, 0.05)
        nn.init.xavier_uniform_(self.lstm.weight_ih_l0)
        nn.init.orthogonal_(self.lstm.weight_hh_l0)
        nn.init.xavier_uniform_(self.dense.weight)
        for bias in (self.lstm.bias_ih_l0, self.lstm.bias_hh_l0, self.dense.bias):
            nn.init.zeros_(bias)
        self.lstm.bias_ih_l0.data[1:2] = 1  # the forget bias
        self.lstm.bias_hh_l0.requires_grad_(False)  # Keras has one bias vector

    def forward(self, x):
        return self.activation(self.dense(self.lstm(self.embedding(x))[0][:, -1]))


def program(fixed, run):
    (x, y), (xv, yv) = reviews(50441, 100, 5000, 1000)
    y = y.reshape(-1, 1).astype(np.float32)
    model = Net(fixed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(2):
            for xb, yb in minibatches(x, y, 32):
                optimizer.zero_grad()
                loss = keras.losses.binary_crossentropy(yb, model(xb)).mean()
                loss.backward()
                run.batch()
                optimizer.step()
