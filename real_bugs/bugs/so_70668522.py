"""Why are the gradients not equivalent when using loss.backward() v.s torch.auto.grad?

library  PyTorch
symptom  the training with loss.backward does not work, and the same steps with autograd.grad work
kind     training loop
defect   no step sets the gradients back to zero, so loss.backward adds every new gradient to the old ones
fix      model.zero_grad before every backward pass
data     same, 6,000 images of MNIST with the 1,000 steps of the post
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, out_dims):
        super().__init__()
        self.conv1 = nn.Conv2d(1, out_dims, 3, stride=3, padding=1)
        self.conv2 = nn.Sequential(nn.Conv2d(out_dims, out_dims * 2, 3), nn.BatchNorm2d(out_dims * 2), nn.ReLU())
        self.conv3 = nn.Sequential(nn.Conv2d(out_dims * 2, out_dims * 4, 4, stride=2, padding=1),
                                   nn.BatchNorm2d(out_dims * 4), nn.ReLU(), nn.Flatten())
        self.fc = nn.Linear(out_dims * 4 * 16, 10)

    def forward(self, x):
        for layer in self.children():
            x = layer(x)
        return x


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 6000, 1000)
    x, xv = [pixels.reshape(-1, 1, 28, 28).astype(np.float32) / 255 for pixels in (x, xv)]
    m = Net(5)
    run.watch(m, xv, lambda: accuracy(output(m, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(5):
            for xb, yb in minibatches(x, y, 300, shuffle=False):
                if fixed:
                    m.zero_grad()
                loss = F.cross_entropy(m(xb), yb.long())
                loss.backward()
                run.batch()
                with torch.no_grad():
                    for p in m.parameters():
                        p -= 0.1 * p.grad
