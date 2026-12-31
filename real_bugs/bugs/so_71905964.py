"""PyTorch autoencoder produces only one image

library  PyTorch
symptom  every image gives the same output, which looks like a mix of all digits
kind     learning rate
defect   a learning rate of 0.1 for Adam
fix      a learning rate of 0.0001, and 10 epochs instead of 5
data     same, MNIST with 10,000 training rows, and half of the steps of the post
"""
from realbugs.kit import *


class AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 36), nn.ReLU(),
            nn.Linear(36, 18), nn.ReLU(),
            nn.Linear(18, 9),
        )
        self.decoder = nn.Sequential(
            nn.Linear(9, 18), nn.ReLU(),
            nn.Linear(18, 36), nn.ReLU(),
            nn.Linear(36, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, 28 * 28), nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def program(fixed, run):
    (x, _), (xv, _) = images("mnist", 10000, 500)
    x, xv = [a.reshape(-1, 28 * 28).astype(np.float32) / 255 for a in (x, xv)]
    model = AE()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4 if fixed else 1e-1, weight_decay=1e-8)
    run.watch(model, xv, lambda: minus_error(output(model, xv), xv))
    for epoch in run.epochs(15):
        for _ in range(2 if fixed else 1):  # 10 epochs instead of 5
            for image, target in minibatches(x, x, 32):
                loss = F.mse_loss(model(image), target)
                optimizer.zero_grad()
                loss.backward()
                run.batch()
                optimizer.step()
