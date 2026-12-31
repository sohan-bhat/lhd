"""Wny is the loss during fitting of a Tensorflow Probabilistic model always ```nan```

library  Keras, TensorFlow Probability
symptom  the loss is nan in the first epoch and the accuracy is 0.0978
kind     loss
defect   OneHotCategorical gets raw outputs as probs, and the log of a negative output is nan
fix      the layer tfpl.OneHotCategorical, which takes the raw outputs as logits
data     same, 2,000 MNIST images, here with pixels from 0 to 1, with 945 steps
"""
from realbugs.kit import *


def program(fixed, run):
    (x_train, y_train), (x_test, y_test) = images("mnist", 2000, 1000)
    x_train, x_test = [a.reshape(-1, 28, 28, 1).astype(np.float32) / 255 for a in (x_train, x_test)]

    def nll(y_true, t):
        logits = t if fixed else torch.log(t)  # log_prob of OneHotCategorical with logits or with probs
        return softmax_loss(logits, y_true)

    model = Sequential([
        Input(shape=(28, 28, 1)),
        layers.Conv2D(8, (5, 5), activation="relu", padding="valid"),
        layers.MaxPooling2D((6, 6)),
        layers.Flatten(),
        layers.Dense(10),
    ])
    model.compile(loss=nll, optimizer=keras.optimizers.RMSprop())
    run.fit(model, x_train, one_hot(y_train, 10), epochs=15, probe=x_test,
            score=lambda: accuracy(output(model, x_test), y_test))
