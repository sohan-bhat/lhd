"""Convert Tensoflow model to PyTorch model - model isn't learning

library  PyTorch
symptom  the accuracy stays at 0.50 and the loss at 0.693 for 10 epochs
kind     network
defect   view mixes the words and the embedding before the convolution, which also has no relu
fix      moveaxis in place of view, and a relu after the convolution
data     same, 4,000 IMDB reviews with the 5,000 most frequent words
scale    reviews of 100 words instead of 400
"""
from realbugs.kit import *


class MyModel(nn.Module):
    def __init__(self, fixed, vocab_size=5000, input_len=100, embedding_dims=50, kernel_size=3, filters=250, hidden_dims=250):
        super().__init__()
        self.fixed = fixed
        self.embedding_dims = embedding_dims
        self.input_len = input_len
        self.embedding = nn.Embedding(vocab_size, embedding_dims)
        self.dropout1 = nn.Dropout(p=0.2)
        self.conv1d = nn.Conv1d(embedding_dims, filters, kernel_size)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.linear1 = nn.Linear(hidden_dims, hidden_dims)
        self.dropout2 = nn.Dropout(p=0.2)
        self.activation = nn.ReLU()
        self.output = nn.Linear(hidden_dims, 1)
        self.activation2 = nn.Sigmoid()

    def forward(self, x):
        x = self.dropout1(self.embedding(x))
        if self.fixed:
            x = self.activation(self.conv1d(x.moveaxis(-1, -2)))
        else:
            x = self.conv1d(x.view(-1, self.embedding_dims, self.input_len))
        x = self.pool(x).squeeze(-1)
        x = self.activation(self.dropout2(self.linear1(x)))
        return self.activation2(self.output(x))


def pad_after(x):
    """Moves the zeros to the end of each review, like padding="post"."""
    return np.stack([np.concatenate([row[row > 0], row[row == 0]]) for row in x])


def program(fixed, run):
    (x, y), (xv, yv) = reviews(5000, 100, 4000, 1000)
    x, xv = pad_after(x), pad_after(xv)
    model = MyModel(fixed)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    crit = nn.BCELoss()
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(x, y.astype(np.float32), 32):
            opt.zero_grad()
            loss = crit(model(xb).view(-1), yb)
            loss.backward()
            run.batch()
            opt.step()
