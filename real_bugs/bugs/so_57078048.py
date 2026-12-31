"""Combined GRU and CNN network always returns the same value for all inputs

library  PyTorch
symptom  the outputs stay near 2.02 and 1.15 for every input, while the labels go from 0 to 10
kind     training loop
defect   the gradients are never set to zero, so the gradients of all batches add up
fix      zero_grad before every backward pass
data     stand-in, 300 sequences of 5 pictures with up to 10 moving and 10 still squares, labels are both counts
scale    pictures of 68x68, so the GRU reads 16 steps and not 6,400
"""
from realbugs.kit import *

SEQ = 5


class GRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1 * SEQ, 4 * SEQ, 5)
        self.conv2 = nn.Conv2d(4 * SEQ, 8 * SEQ, 5)
        self.conv3 = nn.Conv2d(8 * SEQ, 16 * SEQ, 5)
        self.rnn = nn.GRU(input_size=SEQ, hidden_size=64, num_layers=1, batch_first=True)
        self.linear = nn.Linear(64, 2)

    def forward(self, t):
        t = F.max_pool2d(F.relu(self.conv1(t)), 2, 2)
        t = F.max_pool2d(F.relu(self.conv2(t)), 4, 4)
        t = F.max_pool2d(F.relu(self.conv3(t)), 3, 3)
        t = t.reshape(-1, SEQ, 16).permute(0, 2, 1)
        t, h_n = self.rnn(t)
        return self.linear(t[:, -1])


def sequences(count):
    rng = np.random.default_rng(0)
    x = np.zeros((count, SEQ, 68, 68))
    y = rng.integers(0, 11, (count, 2)).astype(float)
    for row in range(count):
        for i in range(int(y[row].sum())):
            place = rng.uniform(0, 62, 2)
            speed = rng.choice([-5, 5], 2) if i < y[row, 0] else np.zeros(2)
            for frame in range(SEQ):
                a, b = ((place + frame * speed) % 62).astype(int)
                x[row, frame, a:a + 6, b:b + 6] = 1
    return split(x, y)


def program(fixed, run):
    (x, y), (xv, yv) = sequences(400)
    nw = GRU()
    run.watch(nw, xv, lambda: minus_error(output(nw, xv), yv))
    for epoch in run.epochs(15):
        for current_batch, current_labels in minibatches(x, y, 6):
            loss = F.mse_loss(nw(current_batch), current_labels)
            if fixed:
                nw.zero_grad()
            loss.backward()
            run.batch()
            optimizer = torch.optim.Adam(nw.parameters(), lr=0.001)  # the post gives no learning rate
            optimizer.step()
