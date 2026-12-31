"""Regularization of over-excited activation values in Tensorflow 2.0 Keras

library  Keras, TensorFlow 2.0
symptom  the classification loss goes down, but the custom loss for high activations gets bigger
kind     loss
defect   the custom loss counts the activations above a threshold, which gives no gradient
fix      a loss proportional to the amount by which each activation exceeds the threshold
data     same, 1,500 images of MNIST divided by 255
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, _) = images("mnist", 1500, 500)
    x, xv = [a[..., None].astype(np.float32) / 255 for a in (x, xv)]

    def taboo_loss(y_true, y_pred):
        over = y_pred - y_true[0]
        if fixed:
            return 0.01 * keras.ops.sum(keras.ops.relu(over))
        return 0.01 * keras.ops.sum(keras.ops.cast(over > 0, "float32"))

    y_input = Input(shape=(28, 28, 1))
    layer1 = layers.Conv2D(10, (5, 5), activation="relu", padding="same")(y_input)
    layer2 = layers.MaxPooling2D((2, 2), strides=(1, 1), padding="valid")(layer1)
    layer3 = layers.Conv2D(20, (5, 5), activation="relu", padding="valid")(layer2)
    layer4 = layers.MaxPooling2D((2, 2), strides=(2, 2), padding="valid")(layer3)
    layer5 = layers.SpatialDropout2D(0.5)(layer4)
    layer6 = layers.Flatten()(layer5)
    output_layer = layers.Dense(10, activation="softmax")(layer6)
    model = Model(inputs=y_input, outputs=[output_layer, layer3])
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.1), loss=["binary_crossentropy", taboo_loss])

    def score():
        """Minus the number of activations above the threshold in each image, which the author wants to be low."""
        with torch.no_grad():
            active = model(torch.tensor(xv), training=False)[1]
        return -float((active > 0.5).float().sum(dim=(1, 2, 3)).mean())

    thresholds = np.full((len(x), 1), 0.5, dtype=np.float32)
    run.fit(model, x, [one_hot(y, 10), thresholds], epochs=10, batch_size=32, probe=xv, score=score)
