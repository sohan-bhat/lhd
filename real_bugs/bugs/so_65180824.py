"""RNN and LSTM give low accuracy compared to dense layers

library  Keras, rebuilt in PyTorch
symptom  the accuracy on the test set stays near 0.36, while a dense network gets more than 0.75
kind     other
defect   each text is a row with 0 or 1 for every word of the list, and Embedding needs the word numbers
fix      each text is the row of word numbers in the order of the text
data     same, 2,000 Reuters news with 46 topics, with five passes in every recorded epoch
scale    a list of 120 words instead of 8,982, texts of 50 words, and word vectors and units divided by 2
"""
from realbugs.kit import *


class Net(nn.Module):
    """The layers of the post with the start weights of Keras."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(120, 32)
        self.lstm = nn.LSTM(32, 32, batch_first=True)
        self.dropout = nn.Dropout(0.2)
        self.dense = nn.Linear(32, 46)
        nn.init.uniform_(self.embedding.weight, -0.05, 0.05)
        nn.init.xavier_uniform_(self.lstm.weight_ih_l0)
        nn.init.orthogonal_(self.lstm.weight_hh_l0)
        nn.init.xavier_uniform_(self.dense.weight)
        for bias in (self.lstm.bias_ih_l0, self.lstm.bias_hh_l0, self.dense.bias):
            nn.init.zeros_(bias)
        self.lstm.bias_ih_l0.data[32:64] = 1  # the forget bias
        self.lstm.bias_hh_l0.requires_grad_(False)  # Keras has one bias vector

    def forward(self, x):
        x = self.lstm(self.embedding(x))[0][:, -1]
        return keras.activations.softmax(self.dense(self.dropout(x)))


def vectorize_sequences(sequences):
    results = np.zeros((len(sequences), 120), dtype=int)
    for i, sequence in enumerate(sequences):
        results[i, sequence[sequence > 0]] = 1  # 0 fills up short texts and is no word
    return results


def program(fixed, run):
    (x, y), (xv, yv) = reviews(120, 50, 2000, 1000, name="reuters")
    if not fixed:
        x, xv = vectorize_sequences(x), vectorize_sequences(xv)
    model = Net()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(5):
            for xb, yb in minibatches(x, one_hot(y, 46), 256):
                optimizer.zero_grad()
                loss = keras.losses.categorical_crossentropy(yb, model(xb)).mean()
                loss.backward()
                run.batch()
                optimizer.step()
