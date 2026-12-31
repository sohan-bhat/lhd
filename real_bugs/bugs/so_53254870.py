"""How to use a different CNN without losing accuracy

library  Keras
symptom  an accuracy of about 10 percent on MNIST after one epoch
kind     last activation
defect   no activation on the last layer, although categorical_crossentropy needs probabilities
fix      a softmax on the last layer
data     same, 5,000 MNIST images with pixels from 0 to 1, with 400 steps instead of 469
scale    all filters and hidden units divided by 4, and only the inner 20x20 pixels of the images
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 5000, 1000)
    x, xv = [a[:, 4:24, 4:24, None].astype(np.float32) / 255 for a in (x, xv)]
    input_layer = Input(shape=(20, 20, 1))
    conv1 = layers.Conv2D(8, (1, 1), activation="relu")(input_layer)
    pool1 = layers.MaxPooling2D(2, 2)(conv1)
    conv2_1 = layers.Conv2D(16, (1, 1), activation="relu", padding="same")(pool1)
    pool2_1 = layers.MaxPooling2D(2, 2)(conv2_1)
    drop2_1 = layers.Dropout(0.5)(pool2_1)
    conv2_2 = layers.Conv2D(16, (1, 1), activation="relu", padding="same")(pool1)
    pool2_2 = layers.MaxPooling2D(2, 2)(conv2_2)
    drop2_2 = layers.Dropout(0.5)(pool2_2)
    conv3_1 = layers.Conv2D(64, (1, 1), activation="relu", padding="same")(drop2_1)
    conv3_2 = layers.Conv2D(64, (1, 1), activation="relu", padding="same")(drop2_2)
    merged = layers.Concatenate(axis=-1)([conv3_1, conv3_2])
    merged = layers.Dropout(0.5)(merged)
    merged = layers.Flatten()(merged)
    fc1 = layers.Dense(250, activation="relu")(merged)
    fc2 = layers.Dense(125, activation="relu")(fc1)
    out = layers.Dense(10, activation="softmax" if fixed else None)(fc2)
    model = Model(input_layer, out)
    model.compile(loss="categorical_crossentropy", optimizer=keras.optimizers.Adadelta(learning_rate=1.0))
    run.fit(model, x, one_hot(y, 10), epochs=10, batch_size=128, probe=xv, score=lambda: accuracy(output(model, xv), yv))
