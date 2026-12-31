"""Loss doesn't decrease in training the pytorch RNN

library  PyTorch
symptom  the loss goes up and down and never decreases
kind     training loop
defect   optimizer.step() is missing after loss.backward()
fix      optimizer.step() after loss.backward()
data     stand-in, 195 phrases of 6 invented words with vectors of 50 numbers and a sentiment from 0 to 4
"""
from realbugs.kit import *


class RNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.i2h = nn.Linear(input_size, hidden_size)
        self.h2o = nn.Linear(hidden_size, output_size)
        self.h2h = nn.Linear(hidden_size, hidden_size)
        self.relu = nn.Tanh()
        self.sigmoid = nn.LogSigmoid()

    def step(self, input, hidden):
        hidden_new = self.relu(self.i2h(input) + self.h2h(hidden))
        output = self.h2o(hidden)
        output = self.sigmoid(output)
        return output, hidden_new

    def forward(self, phrases):
        """The output after the last word of each phrase."""
        hidden = torch.zeros(len(phrases), self.hidden_size)
        for word in phrases.unbind(1):
            output, hidden = self.step(word, hidden)
        return output


def phrases(count):
    rng = np.random.default_rng(0)
    vectors, moods = rng.normal(size=(300, 50)) * 0.4, rng.normal(size=300)
    words = rng.integers(0, 300, (count, 6))
    sentiment = np.clip(np.round(2 + moods[words].mean(1) * 2.5), 0, 4)
    return torch.tensor(vectors[words]).float(), torch.tensor(sentiment / 4).float()[:, None]


def program(fixed, run):
    x, y = phrases(395)
    x, y, xv, yv = x[:195], y[:195], x[195:], y[195:]
    model = RNN(50, 50, 1)
    # As in old PyTorch, the optimizer changes the weights with no notice to autograd, which still holds the
    # graph of all older phrases, because the hidden state goes on from phrase to phrase.
    weights = [p.data for p in model.parameters()]
    optimizer = torch.optim.Adam(weights, lr=0.0005)
    hidden = torch.zeros(1, 50)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(15):
        for i in range(13 * epoch - 13, 13 * epoch):
            for word in x[i]:
                out, hidden = model.step(word, hidden)
            loss = F.mse_loss(out, y[i:i + 1])
            loss.backward(retain_graph=True)
            run.batch()
            if fixed:
                for weight, p in zip(weights, model.parameters()):
                    weight.grad = p.grad
                optimizer.step()
