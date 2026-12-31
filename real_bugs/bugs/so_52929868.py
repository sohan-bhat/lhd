"""Simple binary classification by CNN with Keras, But got only 50% acc

library  Keras
symptom  the loss stays at 7.9712 and the accuracy at 0.5 for more than 200 epochs
kind     last activation
defect   a softmax on a single output is always 1
fix      a sigmoid on the last layer
data     same, batches of four white and four black images
"""
from realbugs.kit import *


def program(fixed, run):
    img_height = img_width = 150
    y = np.array([1, 0] * 4, dtype=np.float32)
    x = np.ones((8, img_height, img_width, 3), dtype=np.float32) * y[:, None, None, None]
    model = Sequential()
    model.add(Input(shape=(img_height, img_width, 3)))
    model.add(layers.Conv2D(filters=1, kernel_size=(1, 1), padding="same", activation="relu"))
    model.add(layers.MaxPooling2D(pool_size=(img_height // 2, img_height // 2)))
    model.add(layers.Flatten())
    model.add(layers.Dense(1, activation="sigmoid" if fixed else "softmax"))
    model.compile(optimizer="rmsprop", loss="binary_crossentropy")
    run.watch(model, x, lambda: binary_accuracy(output(model, x), y))
    for epoch in run.epochs(10):
        for step in range(180):
            model.train_on_batch(x, y)
            run.batch()
