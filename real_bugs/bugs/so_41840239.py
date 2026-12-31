"""Embedding vectors not being updated when using Tensorflow on window classification

library  TensorFlow 1, rebuilt in PyTorch
symptom  the accuracy is near zero
kind     loss
defect   the softmax and the logarithm of the loss are written by hand, which is not stable
fix      the sparse softmax cross-entropy loss of TensorFlow on the values before the softmax
data     stand-in, sentences from a random grammar with 200 words and 10 tags
scale    50 numbers for each word and 300 hidden units, because the post does not show these two sizes
"""
from realbugs.kit import *


def generate_windows(words):
    padded = np.pad(words, 2)
    return np.stack([padded[i:i + 5] for i in range(len(words))])


def tagged_sentences(count):
    """Each tag has 20 words of its own, and the next tag depends on the last one. Word 0 is the padding."""
    rng = np.random.default_rng(0)
    grammar = rng.dirichlet(np.full(10, 0.3), 10)
    sentences = []
    for _ in range(count):
        tags = [rng.integers(10)]
        for _ in range(rng.integers(5, 20)):
            tags.append(rng.choice(10, p=grammar[tags[-1]]))
        tags = np.array(tags)
        sentences.append((torch.tensor(generate_windows(1 + 20 * tags + rng.integers(0, 20, len(tags)))), torch.tensor(tags)))
    return sentences


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.word_vecs = nn.Embedding(201, 50)
        self.layer0 = nn.Linear(5 * 50, 300)
        self.layer1 = nn.Linear(300, 10)
        self.fixed = fixed
        nn.init.uniform_(self.word_vecs.weight, -1, 1)
        for layer in (self.layer0, self.layer1):
            nn.init.uniform_(layer.weight, 0, 1)
            nn.init.zeros_(layer.bias)

    def forward(self, ind):
        y0 = torch.tanh(self.layer0(self.word_vecs(ind).flatten(1)))
        y1 = self.layer1(y0)
        return y1 if self.fixed else torch.softmax(y1, dim=1)


def program(fixed, run):
    sentences = tagged_sentences(1200)
    train, held_out = sentences[:1000], sentences[1000:]
    xv, yv = torch.cat([s[0] for s in held_out]), torch.cat([s[1] for s in held_out])
    net = Net(fixed)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.5)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(200):
            inds, tags = random.choice(train)
            y1 = net(inds)
            if fixed:
                loss = F.cross_entropy(y1, tags)
            else:
                loss = -(F.one_hot(tags, 10) * torch.log(y1)).sum(dim=1).mean()
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
