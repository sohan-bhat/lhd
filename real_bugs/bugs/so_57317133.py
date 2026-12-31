"""Why does this simple tf.keras model not train after converting to a tensorflow estimator?

library  Keras, TensorFlow 1, rebuilt in PyTorch
symptom  the evaluation loss does not come down, and more steps make no difference
kind     loss
defect   targets of shape (64) and outputs of shape (64, 1) give a loss over 64 x 64 pairs
fix      targets of shape (64, 1) and more training steps
data     same, the generator of the post, with 240 steps in both versions in place of 10
"""
from realbugs.kit import *


def program(fixed, run):
    rng = np.random.default_rng(0)
    x, xv = rng.normal(size=(2, 1000, 2)).astype(np.float32)
    y, yv = x.mean(axis=1), xv.mean(axis=1)
    if fixed:
        y = y.reshape(-1, 1)
    model = nn.Linear(2, 1)
    nn.init.xavier_uniform_(model.weight)
    nn.init.zeros_(model.bias)
    adam = torch.optim.Adam(model.parameters(), lr=0.1, eps=1e-7)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(15):
        for xb, yb in minibatches(x, y, 64):
            adam.zero_grad()
            loss = (model(xb) - yb).square().mean()
            loss.backward()
            run.batch()
            adam.step()
