"""Deep autoencoder keeping constant accuracy in keras

library  Keras
symptom  the loss stays near -17,015,624 and the accuracy at 0.4462
kind     input scale
defect   raw columns with values far above 1 are the targets of a sigmoid output
fix      all columns are normalized to the range from 0 to 1
data     stand-in, 7,412 rows with 48 mixed columns from 6 hidden causes, with a mean value near 1 million
"""
from realbugs.kit import *


def frame(count):
    """Columns with units from single digits to tens of millions."""
    rng = np.random.default_rng(0)
    share = 1 / (1 + np.exp(-rng.normal(size=(count, 6)) @ rng.normal(size=(6, 48))))
    return (share * 10 ** rng.uniform(0, 7.7, 48)).astype(np.float32)


def program(fixed, run):
    x = frame(9412)
    x, xv = x[:7412], x[7412:]
    low, high = x.min(0), x.max(0)
    truth = (xv - low) / (high - low)
    if fixed:
        x, xv = (x - low) / (high - low), truth
    input_enc = Input(shape=(48,))
    hidden_1 = layers.Dense(30, activation="relu")(input_enc)
    hidden_11 = layers.Dense(20, activation="relu")(hidden_1)
    code = layers.Dense(10, activation="relu")(hidden_11)
    hidden_22 = layers.Dense(20, activation="relu")(code)
    hidden_2 = layers.Dense(30, activation="relu")(hidden_22)
    output_enc = layers.Dense(48, activation="sigmoid")(hidden_2)
    autoencoder = Model(input_enc, output_enc)
    autoencoder.compile(optimizer="adam", loss="binary_crossentropy")

    def score():  # the error of every column in shares of the range of the column
        out = output(autoencoder, xv)
        return minus_error(out if fixed else (out - low) / (high - low), truth)

    x = np.tile(x, (2, 1))  # two passes in each recorded epoch
    run.fit(autoencoder, x, x, epochs=15, batch_size=80, shuffle=True, probe=xv, score=score)
