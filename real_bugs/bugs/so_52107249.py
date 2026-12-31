"""NaN in the expected values, even though masked, introduces NaN in weight matrix

library  Keras
symptom  all outputs are nan after one step with nan targets, although the loss of this step is 0
kind     loss
defect   the mask sets the loss to 0 only after the squared error, so the gradient is 0 times nan
fix      a nan target is replaced by the output of the network before the squared error
data     same, the generator of the post, with nan targets in every fifth batch and 1,500 batches in all
"""
from realbugs.kit import *


def loss_0_where_nan(loss_function, fixed):
    def filtered_loss_function(y_true, y_pred):
        if fixed:
            return loss_function(keras.ops.where(keras.ops.isnan(y_true), y_pred, y_true), y_pred)
        with_nans = loss_function(y_true, y_pred)
        return keras.ops.where(keras.ops.isnan(with_nans), keras.ops.zeros_like(with_nans), with_nans)
    return filtered_loss_function


def random_values(rng, count, missing=False):
    """Three numbers from 0 to 1, the smaller one of the first two, and the larger one of this result and the third."""
    x = rng.random((count, 3)).astype(np.float32)
    low = np.minimum(x[:, :1], x[:, 1:2])
    return x, [low, np.full_like(low, np.nan) if missing else np.maximum(low, x[:, 2:])]


def program(fixed, run):
    inputs = Input(shape=(3,))
    hidden = layers.Dense(2)(inputs)
    min_pred = layers.Dense(1)(hidden)
    max_min_pred = layers.Dense(1)(hidden)
    model = Model(inputs=inputs, outputs=[min_pred, max_min_pred])
    model.compile(
        optimizer=keras.optimizers.Adadelta(learning_rate=1.0),
        loss=[loss_0_where_nan(keras.losses.mean_squared_error, fixed) for _ in range(2)],
        loss_weights=[0.2, 1.0])
    both = Model(inputs, layers.Concatenate()([min_pred, max_min_pred]))
    xv, yv = random_values(np.random.default_rng(0), 500)
    run.watch(model, xv, lambda: minus_error(output(both, xv), np.concatenate(yv, axis=1)))
    for epoch in run.epochs(15):
        for step in range(100):  # two steps, one step with missing targets, and two steps, as in the post
            model.train_on_batch(*random_values(np.random, 2, missing=step % 5 == 2))
            run.batch()
