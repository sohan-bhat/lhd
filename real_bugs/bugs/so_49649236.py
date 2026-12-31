"""Difference between final cell state and RNN output in LSTM Tensorflow?

library  TensorFlow 1, rebuilt in PyTorch
symptom  accuracy of 0.20 and a loss of 3.10 after 400 steps, against 0.86 and 0.20 with the cell state
kind     network
defect   the output of the last time step is used, which is empty for every word shorter than 8 letters
fix      the last cell state of both directions, which is copied over the padded steps
data     same, the 35 words and labels of the post, which are also used for the score
"""
from realbugs.kit import *

WORDS = """Khoury Khoury Nahas Daher Gerges Nazari Maalouf Gerges Naifeh Guirguis Baba Sabbagh Attia Tahan Haddad
Aswad Najjar Dagher Maloof Isa Asghar Nader Gaber Abboud Maalouf Zogby Srour Bahar Mustafa Hanania Daher Tuma Nahas
Saliba Shamoon""".split()
LABELS = [9, 0, 12, 4, 8, 12, 6, 1, 6, 7, 11, 14, 8, 4, 0, 5, 7, 12, 2, 5, 3, 9, 14, 1, 10, 12, 12, 14, 2, 2, 12, 13,
          0, 2, 11]


def code(letter):
    """The number of a letter in the vocabulary of the post."""
    return ord(letter) - ord("A") + 8 if letter.isupper() else ord(letter) - ord("a") + 34


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.embedding = nn.Embedding(88, 250)
        self.forward_cell, self.backward_cell = nn.LSTMCell(250, 150), nn.LSTMCell(250, 150)
        self.dense = nn.Linear(300, 35)
        for p in (self.embedding.weight, self.dense.weight, self.dense.bias):
            nn.init.uniform_(p, -0.01, 0.01)
        limit = math.sqrt(6 / (400 + 600))
        for cell in (self.forward_cell, self.backward_cell):
            for p in cell.parameters():
                nn.init.uniform_(p, -limit, limit) if p.dim() > 1 else nn.init.zeros_(p)
            cell.bias_ih.data[150:300] = 1  # the forget bias

    def read(self, cell, x, length, steps):
        """The output of the last time step, which is 0 after the end of a word, and the last cell state."""
        h = c = x.new_zeros(len(x), 150)
        for t in steps:
            inside = (t < length)[:, None]
            new_h, new_c = cell(x[:, t], (h, c))
            if t == 7:
                last = new_h * inside
            h, c = torch.where(inside, new_h, h), torch.where(inside, new_c, c)
        return last, c

    def forward(self, words):
        x, length = self.embedding(words), (words != 0).sum(1)
        last_w, state_w = self.read(self.forward_cell, x, length, range(8))
        last_r, state_r = self.read(self.backward_cell, x, length, range(7, -1, -1))
        return self.dense(torch.cat([state_w, state_r] if self.fixed else [last_r, last_w], dim=1))


def program(fixed, run):
    x = torch.tensor([[code(letter) for letter in word] + [0] * (8 - len(word)) for word in WORDS])
    y = torch.tensor(LABELS)
    net = Net(fixed)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    run.watch(net, x, lambda: accuracy(output(net, x), y))
    for epoch in run.epochs(10):
        for step in range(40):
            optimizer.zero_grad()
            loss = F.cross_entropy(net(x), y)
            loss.backward()
            run.batch()
            optimizer.step()
