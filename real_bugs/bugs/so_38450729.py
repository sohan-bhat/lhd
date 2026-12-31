"""Keras BFGS training using Scipy minimize

library  Keras
symptom  the training ends after 0 iterations with a loss of 2.499770
kind     optimizer
defect   the step of 0.000000015 for the numerical gradient is lost in the float32 weights
fix      a step of 0.000001
data     same, the two rows of the post, and each recorded epoch is one iteration of BFGS
"""
from scipy.optimize import approx_fprime, minimize

from realbugs.kit import *


def program(fixed, run):
    X = np.array([[-1, 2, -3, -1], [3, 2, -1, -4]]).astype("float")
    Y = np.array([[2], [-1]]).astype("float")
    dense = layers.Dense(1, activation="sigmoid")
    model = Sequential([Input((4,)), dense])

    def loss(W):
        model.set_weights([W[:4].reshape(4, 1), W[4:]])
        return np.sum(np.square(np.subtract(output(model, X), Y))) / len(X)

    eps = 1e-6 if fixed else np.finfo(float).eps ** 0.5
    path = [np.array([1.0, 2.0, 3.0, 4.0, 1.0])]
    minimize(loss, x0=path[0], method="BFGS", options={"eps": eps}, callback=lambda W: path.append(np.copy(W)))

    loss(path[0])
    run.watch(model, X, lambda: minus_error(output(model, X), Y))
    for epoch in run.epochs(20):  # shows the weights and the gradients of the training above to LHD
        before, after = [path[min(step, len(path) - 1)] for step in (epoch - 1, epoch)]
        slope = torch.tensor(approx_fprime(before, loss, eps)).float()
        dense.kernel.value.grad, dense.bias.value.grad = slope[:4].reshape(4, 1), slope[4:]
        run.batch()
        loss(after)
