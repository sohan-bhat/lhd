"""Constant loss during LSTM training - PyTorch

library  PyTorch
symptom  the loss stays at 10.3929 from the first epoch on
kind     last activation
defect   a softmax over an axis of size 1 gives every word the score 1 before the cross entropy
fix      the softmax is removed
data     stand-in, 2,000 word sequences of 20 words from IMDB reviews, with one sequence per step
scale    a vocabulary of 2,000 words instead of 32,600
"""
from realbugs.kit import *


class WordLSTM(nn.Module):
    def __init__(self, vocabulary_size, embedding_dim, hidden_dim, fixed):
        super().__init__()
        self.fixed = fixed
        self.encoder = nn.Embedding(vocabulary_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        self.decoder = nn.Linear(hidden_dim, vocabulary_size)

    def forward(self, sentences):
        """The scores of the next word after every word of a sentence."""
        output, _ = self.lstm(self.encoder(sentences))
        decoded = self.decoder(output)
        if self.fixed:
            return decoded
        return F.softmax(decoded.unsqueeze(1), dim=1).squeeze(1)  # in the post the softmax has an axis of size 1


def program(fixed, run):
    (x, _), (xv, _) = reviews(words=2000, length=20, train=2000, test=500)
    rnn = WordLSTM(2000, 64, 32, fixed)
    optimizer = torch.optim.SGD(rnn.parameters(), lr=0.0005)
    run.watch(rnn, xv[:, :-1], lambda: accuracy(output(rnn, xv[:, :-1]), xv[:, 1:]))
    for epoch in run.epochs(15):
        for _ in range(200):
            sentence = torch.tensor(x[np.random.randint(len(x))]).long()
            optimizer.zero_grad()
            # The post adds the gradients of all beginnings of a sentence before each step.
            loss = F.cross_entropy(rnn(sentence[None, :-1])[0], sentence[1:], reduction="sum")
            loss.backward()
            run.batch()
            optimizer.step()
