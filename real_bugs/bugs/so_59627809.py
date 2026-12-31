"""Loss not converging in visual question answering with keras

library  Keras, rebuilt in PyTorch
symptom  the loss explodes to 2.8e21 within 522 steps, and every question gets the same answer
kind     labels
defect   all rows share one list of zeros, so every answer stays marked in the labels of all later rows
fix      a new list of zeros for each row
data     stand-in, 1,600 generated scenes with red, green and blue squares, and questions about one color
scale    48x72 images instead of 320x480
"""
from realbugs.kit import *


class Net(nn.Module):
    """The layers of the post with the start weights of Keras."""

    def __init__(self):
        super().__init__()
        blocks = []
        for _ in range(4):
            blocks += [nn.Conv2d(4, 4, (3, 1)), nn.Conv2d(4, 4, (1, 3)), nn.MaxPool2d(2)]
        self.image_model = nn.Sequential(*blocks[:-1], nn.Flatten(), nn.Linear(40, 30), nn.ReLU())
        self.embedding = nn.Embedding(12, 30)
        self.lstm1 = nn.LSTM(30, 30, batch_first=True)
        self.lstm2 = nn.LSTM(30, 30, batch_first=True)
        self.dense1 = nn.Linear(60, 512)
        self.dense2 = nn.Linear(512, 512)
        self.dense3 = nn.Linear(512, 13)
        for name, p in self.named_parameters():
            if "bias" in name:
                nn.init.zeros_(p)
            elif "weight_hh" in name:
                nn.init.orthogonal_(p)
            elif name in ("embedding.weight", "dense1.weight", "dense2.weight"):
                nn.init.uniform_(p, -0.05, 0.05)
            else:
                nn.init.xavier_uniform_(p)
        for lstm in (self.lstm1, self.lstm2):
            lstm.bias_ih_l0.data[30:60] = 1  # the forget bias
            lstm.bias_hh_l0.requires_grad_(False)  # Keras has one bias vector

    def forward(self, image, question):
        language = self.lstm2(self.lstm1(self.embedding(question))[0])[0][:, -1]
        h = torch.tanh(self.dense1(torch.cat([self.image_model(image), language], 1)))
        h = torch.tanh(self.dense2(F.dropout(h, 0.3, self.training)))
        return keras.activations.softmax(self.dense3(h))


def scenes(rng, count):
    """RGBA images of 4x6 cells, the questions how many red squares are there and is there a red square, and answers."""
    cells = rng.choice(4, (count, 4, 6), p=[0.88, 0.04, 0.04, 0.04])
    colors = np.array([[90, 90, 90, 255], [220, 40, 40, 255], [40, 200, 40, 255], [40, 40, 220, 255]], np.uint8)
    image = colors[cells].repeat(12, axis=1).repeat(12, axis=2).transpose(0, 3, 1, 2)
    color, kind = rng.integers(0, 3, count), rng.integers(0, 2, count)
    question = np.array([[1, 2, 0, 3, 4, 5], [6, 5, 7, 0, 8, 0]])[kind]
    question[np.arange(count), kind + 2] = 9 + color
    number = (cells == color[:, None, None] + 1).sum(axis=(1, 2))
    return image, question, np.where(kind == 0, number.clip(max=10), 11 + (number > 0))


def program(fixed, run):
    rng = np.random.default_rng(0)
    (image, question, answer), (iv, qv, av) = scenes(rng, 1600), scenes(rng, 640)
    iv = (iv / 255).astype(np.float32)
    model = Net()
    optimizer = torch.optim.RMSprop(model.parameters(), lr=0.001, alpha=0.9, eps=1e-7)
    run.watch(model, (iv, qv), lambda: accuracy(output(model, (iv, qv)), av))
    zeros = [0] * 13
    for epoch in run.epochs(15):
        for start in list(range(0, 1600, 64)) * 2:
            output_batch = []
            for row in range(start, start + 64):
                dummy = zeros[:] if fixed else zeros
                dummy[answer[row]] = 1
                output_batch.append(dummy)
            batch_x1 = torch.tensor(image[start:start + 64] / 255, dtype=torch.float32)
            batch_x2 = torch.tensor(question[start:start + 64])
            batch_y = torch.tensor(output_batch, dtype=torch.float32)
            optimizer.zero_grad()
            loss = keras.losses.categorical_crossentropy(batch_y, model(batch_x1, batch_x2)).mean()
            loss.backward()
            run.batch()
            optimizer.step()
