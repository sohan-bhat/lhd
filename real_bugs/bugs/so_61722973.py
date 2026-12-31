"""why keras embedding not learning (for recommendation system)

library  Keras
symptom  the accuracy stays at 0.4674 and the validation accuracy at 0.4534 in every epoch
kind     last activation
defect   a relu on the single output for two classes
fix      a sigmoid on the output
data     stand-in, a score of 0 or 1 for 9,750 pairs of a user and an item, with 47 percent zeros
scale    100 users and 130 items instead of 3,000 users
"""
from realbugs.kit import *


def scores(users, items):
    """The score of each pair, from the taste of the user and the fame of the item."""
    rng = np.random.default_rng(0)
    liking = rng.normal(size=(users, 1)) + rng.normal(size=items) + rng.normal(0, 0.5, (users, items))
    pairs = np.indices((users, items)).reshape(2, -1).T
    return split(pairs, (liking > np.quantile(liking, 0.47)).ravel().astype(int))


def program(fixed, run):
    (x, y), (xv, yv) = scores(100, 130)
    x, xv = [x[:, :1], x[:, 1:]], (xv[:, :1], xv[:, 1:])
    inputs, vectors = [], []
    for count in (100, 130):
        number = Input(shape=(1,), dtype="int64")
        vector = layers.Embedding(count, 100, embeddings_initializer="he_normal",
                                  embeddings_regularizer=keras.regularizers.l2(1e-6))(number)
        inputs.append(number)
        vectors.append(layers.Dropout(0.3)(layers.Flatten()(vector)))
    h = layers.Concatenate()(vectors)
    h = layers.Dense(50, activation="relu")(h)
    h = layers.Dropout(0.4)(h)
    h = layers.Dense(1, activation="sigmoid" if fixed else "relu")(h)
    model = Model(inputs, h)
    rate = keras.optimizers.schedules.InverseTimeDecay(0.001, decay_steps=1, decay_rate=0.9)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=rate), loss="binary_crossentropy")
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        model.fit(x, y, batch_size=1024, epochs=12, verbose=0, callbacks=[run.batches()])
