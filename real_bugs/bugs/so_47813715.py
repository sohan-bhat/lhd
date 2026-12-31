"""pytorch loss value not change

library  PyTorch
symptom  the parameters change only a little in each epoch, and the accuracy stays the same
kind     optimizer
defect   a weight decay of 0.1 in Adam, with a learning rate of 0.01
fix      no weight decay, and a learning rate of 0.001
data     stand-in, 1,920 generated sentences of 24 words with word vectors of 32 numbers and two classes
"""
from realbugs.kit import *


class FilterLayer(nn.Module):
    def __init__(self, filter_size, embedding_size, sequence_length, out_channels):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(1, out_channels, (filter_size, embedding_size)),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((sequence_length - filter_size + 1, 1), stride=1),
        )
        n = filter_size * embedding_size * out_channels
        self.model[0].weight.data.normal_(0, np.sqrt(2 / n))

    def forward(self, x):
        return self.model(x)


class TextClassifyCnnNet(nn.Module):
    def __init__(self, embedding_size, sequence_length, num_classes, filter_sizes=(3, 4, 5), out_channels=128):
        super().__init__()
        self.filter_layers = nn.ModuleList(
            [FilterLayer(size, embedding_size, sequence_length, out_channels) for size in filter_sizes])
        self.linear = nn.Linear(out_channels * len(filter_sizes), num_classes)

    def forward(self, x):
        x = torch.cat([layer(x).flatten(1) for layer in self.filter_layers], dim=1)
        return self.linear(F.dropout(x, p=0.5, training=True))


def sentences(count=2560):
    rng = np.random.default_rng(0)
    vectors = rng.normal(0, 0.15, (1000, 32))
    y = rng.integers(0, 2, count)
    words = rng.integers(60, 1000, (count, 24))
    # Three words of each sentence come from the 30 words that only one class has.
    words[:, :3] = rng.integers(0, 30, (count, 3)) + 30 * y.reshape(-1, 1)
    return split(vectors[rng.permuted(words, axis=1)][:, None], y)


def program(fixed, run):
    (x, y), (xv, yv) = sentences()
    net = TextClassifyCnnNet(32, 24, 2)
    if fixed:
        optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    else:
        optimizer = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=0.1)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(2):
            for xb, yb in minibatches(x, y, 64, shuffle=False):
                optimizer.zero_grad()
                loss = F.cross_entropy(net(xb), yb)
                loss.backward()
                run.batch()
                optimizer.step()
